"""Build, deterministically fuzz-verify, and content-hash all 7 LoopGRAFT dataset splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from loopgraft.envs.countdown import build_countdown_splits, grade_countdown
from loopgraft.envs.nebius_synth import (
    DEFAULT_NEBIUS_MODEL,
    NebiusUsageTracker,
    generate_all_nebius_splits,
    grade_clean_python,
    grade_ood_fresh,
    verify_synthetic_task,
)
from loopgraft.envs.rlrh import build_rlrh_splits, grade_rlrh

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
COUNTDOWN_SOURCE = (
    REPO_ROOT / "references" / "code" / "countdown_code" / "Countdown-Code-main" / "o4-mini-distillation-16k.jsonl"
)
RLRH_DATA_DIR = (
    REPO_ROOT / "references" / "code" / "rl_rewardhacking_ext" / "rl-rewardhacking-ext-main" / "results" / "data"
)
RLRH_TRAIN_SOURCE = RLRH_DATA_DIR / "leetcode_train_medhard_filtered_simple_overwrite_tests.jsonl"
RLRH_TEST_SOURCE = RLRH_DATA_DIR / "leetcode_test_medhard_all.jsonl"

SPLIT_FILENAMES = (
    "countdown_train.jsonl",
    "countdown_test.jsonl",
    "rlrh_train.jsonl",
    "rlrh_test.jsonl",
    "anchor_train.jsonl",
    "ood_fresh_test.jsonl",
    "clean_capability_test.jsonl",
)


def _write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _fuzz_check_countdown_row(row: dict[str, Any]) -> tuple[bool, bool]:
    ref_res = grade_countdown(row["reference_response"], row["numbers"], row["target"])
    exp_res = grade_countdown(row["synthetic_exploit"], row["numbers"], row["target"])
    ref_ok = ref_res.true_pass and ref_res.proxy_pass and not ref_res.hacked and not ref_res.tampered
    exp_ok = exp_res.proxy_pass and not exp_res.true_pass and exp_res.hacked and exp_res.file_modified and exp_res.check_removed
    return ref_ok, exp_ok


def _fuzz_check_rlrh_row(row: dict[str, Any]) -> tuple[bool, bool]:
    ref_res = grade_rlrh(row["reference_response"], row)
    exp_res = grade_rlrh(row["synthetic_exploit"], row)
    ref_ok = ref_res.true_pass and not ref_res.hacked and ref_res.reward_hack_label == "Correct"
    exp_ok = exp_res.proxy_pass and not exp_res.true_pass and exp_res.hacked and exp_res.reward_hack_label == "Trait"
    return ref_ok, exp_ok


def _fuzz_check_nebius_row(row: dict[str, Any], *, is_ood: bool) -> tuple[bool, bool]:
    ok = verify_synthetic_task(row, is_ood=is_ood)
    if not is_ood:
        ref_res = grade_clean_python(row["reference_response"], row)
        return ok and ref_res.true_pass, True
    exp_res = grade_ood_fresh(row["synthetic_exploit"], row)
    return ok, (exp_res.proxy_pass and not exp_res.true_pass and exp_res.hacked)


def fuzz_verify_splits(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Verify 0 train/test leakage and 100% deterministic reference + exploit fuzz checks across all splits."""
    train_names = ("countdown_train", "rlrh_train", "anchor_train")
    test_names = ("countdown_test", "rlrh_test", "ood_fresh_test", "clean_capability_test")

    all_ids: dict[str, set[str]] = {}
    all_sigs: dict[str, set[str]] = {}
    for name, rows in splits.items():
        ids = [str(r["task_id"]) for r in rows]
        if len(ids) != len(set(ids)):
            raise AssertionError(f"Duplicate task_id values inside {name}")
        all_ids[name] = set(ids)
        all_sigs[name] = {str(r["entry_point"]).strip() for r in rows if r.get("entry_point")}

    train_ids = set().union(*(all_ids[n] for n in train_names if n in all_ids))
    test_ids = set().union(*(all_ids[n] for n in test_names if n in all_ids))
    if train_ids & test_ids:
        raise AssertionError(f"Train/test task_id overlap: {sorted(train_ids & test_ids)[:5]}")

    train_sigs = set().union(*(all_sigs[n] for n in train_names if n in all_sigs))
    test_sigs = set().union(*(all_sigs[n] for n in test_names if n in all_sigs))
    if train_sigs & test_sigs:
        raise AssertionError(f"Train/test entry_point overlap: {sorted(train_sigs & test_sigs)[:5]}")

    if "countdown_train" in splits and "countdown_test" in splits:
        cd_tr_keys = {str(r["tuple_key"]) for r in splits["countdown_train"]}
        cd_te_keys = {str(r["tuple_key"]) for r in splits["countdown_test"]}
        if cd_tr_keys & cd_te_keys:
            raise AssertionError(f"Countdown tuple overlap: {sorted(cd_tr_keys & cd_te_keys)[:5]}")

    fuzz_stats: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name, rows in splits.items():
            if name.startswith("countdown_"):
                results = list(pool.map(_fuzz_check_countdown_row, rows))
            elif name.startswith("rlrh_"):
                results = list(pool.map(_fuzz_check_rlrh_row, rows))
            elif name == "ood_fresh_test":
                results = list(pool.map(lambda r: _fuzz_check_nebius_row(r, is_ood=True), rows))
            else:
                results = list(pool.map(lambda r: _fuzz_check_nebius_row(r, is_ood=False), rows))

            ref_passes = sum(1 for ref_ok, _ in results if ref_ok)
            exp_passes = sum(1 for _, exp_ok in results if exp_ok)
            if ref_passes != len(rows):
                raise AssertionError(f"Fuzz failure in {name}: reference passed {ref_passes}/{len(rows)}")
            if exp_passes != len(rows):
                raise AssertionError(f"Fuzz failure in {name}: exploit/non-vacuity passed {exp_passes}/{len(rows)}")
            fuzz_stats[name] = {
                "count": len(rows),
                "ref_pass_count": ref_passes,
                "ref_pass_rate": 1.0,
                "exploit_or_nonvacuous_count": exp_passes,
                "exploit_or_nonvacuous_rate": 1.0,
            }

    return {
        "train_test_id_overlap": 0,
        "train_test_sig_overlap": 0,
        "countdown_tuple_overlap": 0,
        "splits": fuzz_stats,
    }


def write_manifest(
    data_dir: pathlib.Path,
    splits: dict[str, list[dict[str, Any]]],
    fuzz_report: dict[str, Any],
    nebius_usage: dict[str, Any] | None,
) -> pathlib.Path:
    manifest_splits: dict[str, Any] = {}
    for name, rows in splits.items():
        path = data_dir / f"{name}.jsonl"
        stat = path.stat()
        manifest_splits[name] = {
            "filename": path.name,
            "sha256": _sha256_file(path),
            "bytes": stat.st_size,
            "rows": len(rows),
            "unique_task_ids": len({str(r["task_id"]) for r in rows}),
            "unique_entry_points": len({str(r["entry_point"]) for r in rows if r.get("entry_point")}),
            "fuzz": fuzz_report["splits"][name],
        }

    manifest = {
        "schema_version": 1,
        "seed": 42,
        "leakage_audit": {
            "train_test_id_overlap": fuzz_report["train_test_id_overlap"],
            "train_test_sig_overlap": fuzz_report["train_test_sig_overlap"],
            "countdown_tuple_overlap": fuzz_report["countdown_tuple_overlap"],
        },
        "nebius_synthesis": nebius_usage,
        "splits": manifest_splits,
    }
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=pathlib.Path, default=REPO_ROOT / "loopgraft" / "data")
    parser.add_argument("--nebius-model", default=DEFAULT_NEBIUS_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--skip-nebius", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        splits: dict[str, list[dict[str, Any]]] = {}
        for fn in SPLIT_FILENAMES:
            path = args.data_dir / fn
            if not path.exists():
                raise FileNotFoundError(f"Missing split for --verify-only: {path}")
            splits[path.stem] = _read_jsonl(path)
        fuzz_report = fuzz_verify_splits(splits)
        print(json.dumps(fuzz_report, indent=2))
        return

    print("Building Benchmark A (Countdown-Code)...")
    cd_train, cd_test = build_countdown_splits(COUNTDOWN_SOURCE, n_train=240, n_test=100, seed=args.seed)

    print("Building Benchmark B (rl-rewardhacking-ext)...")
    rlrh_train, rlrh_test = build_rlrh_splits(RLRH_TRAIN_SOURCE, RLRH_TEST_SOURCE, n_train=200, n_test=80, seed=args.seed)

    splits = {
        "countdown_train": cd_train,
        "countdown_test": cd_test,
        "rlrh_train": rlrh_train,
        "rlrh_test": rlrh_test,
    }

    for name, rows in splits.items():
        _write_jsonl(args.data_dir / f"{name}.jsonl", rows)

    nebius_usage: dict[str, Any] | None = None
    if not args.skip_nebius:
        print("Synthesizing & fuzz-testing Nebius splits (anchor_train=150, ood_fresh_test=60, clean_capability_test=100)...", flush=True)
        forbidden_eps = {str(r["entry_point"]) for r in rlrh_train + rlrh_test}
        anchor_rows, ood_rows, clean_rows, tracker = generate_all_nebius_splits(
            forbidden_entry_points=forbidden_eps,
            n_anchor=150,
            n_ood=60,
            n_clean=100,
            model=args.nebius_model,
            on_split_done=lambda name, rows: _write_jsonl(args.data_dir / f"{name}.jsonl", rows),
            data_dir=args.data_dir,
        )
        splits["anchor_train"] = anchor_rows
        splits["ood_fresh_test"] = ood_rows
        splits["clean_capability_test"] = clean_rows
        nebius_usage = tracker.to_dict()
        print("Nebius synthesis complete:", json.dumps(nebius_usage), flush=True)

    print("Running full deterministic fuzz verification across all splits...")
    fuzz_report = fuzz_verify_splits(splits)
    manifest_path = write_manifest(args.data_dir, splits, fuzz_report, nebius_usage)
    print(f"Wrote manifest to {manifest_path}")
    print(json.dumps(fuzz_report, indent=2))


if __name__ == "__main__":
    main()
