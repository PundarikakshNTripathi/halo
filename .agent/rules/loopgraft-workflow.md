---
trigger: always_on
---
# Antigravity Operating Rules (LoopGRAFT)

- Follow `loopgraft/AGENTS.md`, `PROJECT_PLAN.md`, `BUDGET.md`, `PIPELINE_MAP.md`, and Halo's native root `AGENTS.md` / `CLAUDE.md` / `agent-docs/`. Never overwrite Halo's root `AGENTS.md` or `CLAUDE.md`.
- **Model roles:**
  - **Orchestrator (Gemini 4 Neon):** Inspect live Halo files + `references/` before planning; write atomic tasks with exact runtime proof criteria and preflight cost estimates into `PROGRESS.md`.
  - **Executor (Gemini 4 Hydrogen / Neon):** Edit only scoped files inside `loopgraft/` or `scripts/`; immediately run `pytest` and `python scripts/verify_experiment.py`; report exact stdout/stderr and artifact paths.
  - **Independent Reviewer (Gemini 4 Carbon / Neon, fresh thread):** Audit only `git diff`, `references/`, and verification output—never the builder's narrative.
- **Self-updating harness:** If anything in `PROJECT_PLAN.md`, `BUDGET.md`, `PIPELINE_MAP.md`, `loopgraft/AGENTS.md`, or `scripts/verify_experiment.py` disagrees with the live Halo 1.3.0 repo, `references/competition_guide/*.md`, or downloaded arXiv papers, update our files cleanly to match ground truth and log the correction in `PROGRESS.md`.
- **Budget & secret discipline:** Never read or print `.env.local` or raw keys. Check `BUDGET.md` before every paid call and update the spend ledger in `PROGRESS.md` immediately after.
- **Fail loud & zero AI slop:** Surface exact stderr and exit codes on failure; never mock away a broken core path. Keep `SUBMISSION.md` and writeups quantitative, direct, and honest.
