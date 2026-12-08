# LoopGRAFT Budget & Resource Governance

## Mandatory Spend Controls (Enforced Before Every Paid Call)
1. **Preflight cost estimate:** Before launching ANY GPU job or batch API script, print a 3-line estimate (units × unit price, cumulative spend after job, remaining cap) and log it in `PROGRESS.md`.
2. **One-Way Door stops (PAUSE and ask human before executing):**
   - Any single Modal or HuggingFace GPU job estimated > **$15** (or > 3 GPU-hours).
   - Any single OpenRouter call batch estimated > **$3**.
   - Cumulative spend crossing the **Soft Alert** threshold of ANY platform below.
   - Any batch API run > 500 completions on Baseten, Meta, Nebius, Mistral, or White Circle.
3. **Hard timeouts required (enforced statically by `scripts/verify_experiment.py`):**
   - Every `@app.function` / `@app.cls` in `loopgraft/modal_jobs/` MUST set an explicit `timeout=` (<= 3600s for smoke/mini-rounds; never leave idle vLLM servers alive).
   - Every HuggingFace Job MUST set `--timeout 60m` and cancel on exit.
4. **Never waste OpenRouter ($15 total) on training or synthetic generation:** Use **Nebius ($150)** for synthetic anchor/OOD generation, **Baseten ($200)** and **Meta ($100)** for high-volume trajectory labeling/judging, and reserve **OpenRouter ($15)** strictly for final blinded frontier judging on held-out test sets.
5. **Log exact platform usage:** Record exact GPU type, GPU-hours, model slugs, and token counts in `PROGRESS.md` so the `## Platforms used` writeup table is 100% accurate for partner judges.

## Platform Ledger & Spend Caps
| Platform | Env Var / Auth | Total Credit | Soft Alert | Hard Cap | Authorized Scope |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Modal** | `~/.modal.toml` + Secret `halo-loopgraft-secrets` | $200 | $110 | **$160** | Primary 1× H200/B200 batched HF rollouts, Halo Offline GRPO, 3-seed evals ($40 reserve for clean rerun) |
| **HuggingFace** | `$HF_TOKEN` | 150 credits | 90 cr | **120 cr** | Secondary GPU pool (HF Jobs) for extra seeds/evals + public hosting (model, datasets, trajectories) |
| **White Circle** | `$WHITECIRCLE_API_KEY` | $500 | $250 | **$350** | Chunked `halo run score-offline-grpo` (`max_concurrency: 2`, single `checklist` term) |
| **Baseten** | `$BASETEN_API_KEY` (`https://inference.baseten.co/v1`) | $200 | $50 | **$80** | High-volume blinded judging / trajectory labeling via OpenAI-compatible API (Partner Track; no CLI needed) |
| **Nebius Token Factory** | `$NEBIUS_API_KEY` | $150 | $25 | **$40** | Synthetic clean anchor tasks + fresh OOD loophole split generation (Partner Track) |
| **Meta** | `$META_API_KEY` | $100 | $25 | **$40** | Secondary independent LLM judge / cross-check labeling |
| **OpenRouter** | `$OPENROUTER_API_KEY` | **$15** | $8 | **$12** | **STRICTLY** final blinded frontier judge on held-out test splits only |
| **Mistral** | `$MISTRAL_API_KEY` | $100 (+Pro) | $15 | **$30** | Backup eval judge / overflow anchor generation |
| **OpenAI** | `$OPENAI_API_KEY` | $100 | $30 | **$50** | Emergency Codex CLI debugging only |
| **Firecrawl** | `$FIRECRAWL_API_KEY` | 10,000 cr | 300 cr | **500 cr** | Optional live doc lookups only (skip unless needed; Notion guide is pasted manually in `references/competition_guide/`) |
| **Lovable** | Web account | 100 cr | 60 cr | **80 cr** | Public zero-login interactive writeup & LoopGRAFT Explorer (Day 5) |
| **NVIDIA / Daytona / Tavily / Linkup / You.com** | — | Excluded | $0 | **$0** | Out of scope; do not use or depend on these platforms |
