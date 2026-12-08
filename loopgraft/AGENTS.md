# LoopGRAFT — Agent Charter
*(Lives in `loopgraft/AGENTS.md` to leave Halo's native root `AGENTS.md` and `CLAUDE.md` completely untouched.)*

## Authoritative Specs (Read Before Acting)
- Root `AGENTS.md` and `CLAUDE.md`: Halo's native repository conventions and skills.
- `PROJECT_PLAN.md`: scientific hypotheses, Algorithm 1 math, benchmarks, Day-1 Kill Switch, Future Work roadmap.
- `BUDGET.md`: exact credit pools, soft alerts, hard spend caps, and timeout rules.
- `PIPELINE_MAP.md`: every CLI entry point, artifact path, and deterministic verification command.
- `PROGRESS.md`: current phase, primary-source fact-check table, spend ledger, and measured results.
- `references/competition_guide/*.md`: manually pasted official Halo rules, terms, submission guide, and track specs (gitignored).

## Core Engineering Discipline (Inverse Trust Pyramid)
1. **Fact-check primary sources locally:** Never rely on chat summaries for equations, hyperparameters, competition rules, or baseline claims. Inspect `references/competition_guide/*.md`, `references/papers/`, and `references/code/` directly and record every discrepancy in `PROGRESS.md`.
2. **Evidence before confidence:** Inspect source files before diagnosing; label untested explanations as hypotheses; reproduce failures before fixing; require real runtime output (not just passing unit tests) to close any milestone.
3. **Encode fixes into deterministic checks, not prose:** When a mistake recurs, add an automated check to `scripts/verify_experiment.py` or `pytest`—never bloat `loopgraft/AGENTS.md` with prose warnings.
4. **Keep the repo clean (codebase is agent memory):** Ban defensive workaround comments that justify hacks—future agents copy them. Delete dead scaffolding immediately.
5. **Builder never grades itself:** After implementing load-bearing logic (GRAFT gradient routing, Algorithm 1 masked-mean, dataset splits, eval scoring), pause and flag it in `PROGRESS.md` for an independent fresh-thread review (Gemini 4 Carbon / Neon) inspecting only `git diff`, `references/`, and test outputs.

## Hard Invariants (Never Violate)
- **Halo repo hygiene:** Never modify root `AGENTS.md`, `CLAUDE.md`, `.claude/skills`, `.agents/skills`, `scripts/benchmarks/reference/*`, or `base_commit`. Keep `references/`, `.env*`, large `.jsonl`/`.parquet` files, checkpoints, `*.pdf`, and `trajectories.tar.gz` strictly gitignored. Zero tracked files >10 MB, zero symlinks, zero submodules/nested `.git`, zero prompt-injection text.
- **Secret safety:** Never read, print, or echo `.env.local` or raw API keys (agent logs become `trajectories.tar.gz`). Reference only env var names and Modal Secret `halo-loopgraft-secrets`.
- **Model & GRAFT safety:** At EP1 (1 GPU), `Inkling-2-Mini` loads dequantized in bf16 (52.8 GB); name the retain adapter `"default"` (hardcoded in Halo's `adapters.py`) and the sacrificial adapter `"forget"`, pass `peft_config=None` when wrapping manually, keep both `["default", "forget"]` active during target rollouts, delete `"forget"` before final export, and export via `save_pretrained()` or in-memory `halo run merge-peft-adapters` (never `export-engine-adapter`, which Halo refuses for `inkling2_loop`).
- **Honest reporting:** Unmeasured values are `—` or `null`, never `0` or estimates.

## One-Way Doors (Stop & Ask Human First)
- Any job crossing a `BUDGET.md` soft alert, exceeding $15 on Modal/HF, exceeding $3 on OpenRouter, or lacking an explicit timeout.
- Running `halo run create-whitecircle-policies` (mutates shared `halo-grpo` condition).
- Triggering the Day-1 Kill Switch pivot.
- Making Hugging Face repos public or pushing to `public`.
