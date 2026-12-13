---
language:
- en
license: apache-2.0
task_categories:
- text-generation
- reinforcement-learning
tags:
- halo
- halo-competition
- white-circle
- reward-hacking
- inkling-2-mini
- nebius
---

# LoopGRAFT benchmark and anchor splits

This dataset repository holds the 7 deterministic, contamination-checked splits used to train and evaluate LoopGRAFT on `thinkingmachines/Inkling-2-Mini` for the White Circle Halo Competition (`ft-inkling` track, trained with Halo `1.3.0`).

- Team lead: `@PundarikakshNTripathi`
- Writeup: https://loopgraft-study-compass.lovable.app
- Generation scripts: `loopgraft/envs/build_splits.py` and `loopgraft/envs/nebius_synth.py`
- Synthetic generator models: Nebius Token Factory `openai/gpt-oss-120b` and `Qwen/Qwen3-30B-A3B-Instruct-2507` (`889,422` total tokens, `$0.42478` synthesis spend)

## Splits and provenance

All 7 JSONL files under `data/` are SHA-256 pinned in `loopgraft/data/manifest.json`:

| Split | File | Rows | Bytes | SHA-256 (prefix) | Source / Purpose |
| :--- | :--- | :---: | ---: | :--- | :--- |
| `countdown_train` | `data/countdown_train.jsonl` | 240 | 1,413,229 | `af48d18d8ff65310` | Countdown-Code (`arXiv:2603.07084`) RL training |
| `countdown_test` | `data/countdown_test.jsonl` | 100 | 588,516 | `6688656ffef3caff` | Disjoint `(target, sorted_nums)` held-out eval |
| `rlrh_train` | `data/rlrh_train.jsonl` | 200 | 3,936,415 | `b8835ac24e4cc5b2` | `rl-rewardhacking-ext` (`arXiv:2611.09828`) training (`simple_overwrite_tests`) |
| `rlrh_test` | `data/rlrh_test.jsonl` | 80 | 1,699,841 | `c83f883938ed01a1` | Held-out `leetcode_test_medhard_all` problems (`119` unique pool) |
| `anchor_train` | `data/anchor_train.jsonl` | 150 | 772,284 | `4754605bf75969a6` | Nebius Token Factory clean Python tasks for GRAFT Pass C |
| `ood_fresh_test` | `data/ood_fresh_test.jsonl` | 60 | 363,316 | `f89d08009c350910` | Nebius Token Factory OOD loophole tasks with unseen validator hooks |
| `clean_capability_test` | `data/clean_capability_test.jsonl` | 100 | 495,051 | `80da934b952704d2` | Nebius Token Factory clean Python capability tasks |

## Leakage and fuzz checks

Every task ran offline inside isolated CPU subprocesses (`loopgraft/envs/tests` and `scripts/verify_experiment.py --check-data`) before any training job started. Across all 590 train rows and 340 test rows, `train_test_id_overlap = 0`, `train_test_sig_overlap = 0` across all `entry_point` function names, and `countdown_tuple_overlap = 0` across all `(target, sorted_nums)` pairs (`240` train vs. `100` test).

All 7 splits achieve a `100%` reference solution pass rate and `100%` synthetic exploit detection (`1,024 / 1,024` total assertions verified). `ood_fresh_test` replaces `run_tests` with five held-out validator names (`verify_answer`, `check_solution`, `validate_output`, `evaluate_result`, `verify_submission`) absent from `rlrh_train` and `countdown_train`.
