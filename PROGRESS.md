# LoopGRAFT Progress Ledger

## Status & Deadlines
- **Local freeze:** Sun Dec 13, 2026 — 10:00 PM IST (**Official cutoff:** Dec 13, 11:59 PM PT / Dec 14, 7:59 AM UTC / Dec 14, 1:29 PM IST)
- **Active private branch:** `work` (`origin` = `PundarikakshNTripathi/halo-private` [private]; `public` = `PundarikakshNTripathi/halo` [public fork, final submission only]; `halo` = `whitecircle/halo`)
- **Track & Model:** `ft-inkling` / `thinkingmachines/Inkling-2-Mini` (acknowledged `@PundarikakshNTripathi, 2026-12-08`)
- **Antigravity trajectory log path (Pop!_OS Linux):** `~/.gemini/antigravity/brain/<conversation-id>/.system_generated/logs/transcript.jsonl` (compact) and `transcript_full.jsonl` (full). *(Do not archive raw SQLite `~/.gemini/antigravity/conversations/<conversation-id>.db`; package only project-scoped `.jsonl` files via `scripts/package_trajectories.py` + `trufflehog`.)*
- **Day-1 Kill Switch status:** `PENDING`

## Phase 0 Ground-Truth Fact-Check Audit (Completed 2026-12-08)
| Source | Fact Checked | Verified Locally? | Discrepancy vs. `PROJECT_PLAN.md` (Resolved) |
| :--- | :--- | :---: | :--- |
| `references/competition_guide/*.md` | Cutoff (Dec 14 7:59 AM UTC / 1:29 PM IST), `ft-inkling` rubric (35/20/20/25, 3-seed eval, fresh items, contamination/general checks, top-5 retrain), 6 partner IDs (`white-circle`, `modal`, `baseten`, `nebius`, `openrouter`, `lovable`), 30m non-eval/retrain cap, `submission.yaml` schema `1` | [x] | Public remote is `public` (not `public-fork`). `verify_experiment.py` checked `"Platforms used"` inside `SUBMISSION.md` instead of public `writeup` and lacked strict YAML template-key parity check. Fixed in docs & `verify_experiment.py`. |
| `2610.17062` + `jnward_GRAFT` | Alg. 1 masked-mean advantage `(r - mean(r[unflagged])) / (std(r_all, ddof=1) + 1e-4)` (unclipped); all-flagged fallback `r.mean()`; `FORGET` scale `κ_F = (n_R+n_F)/n_F = 2.0`; `SplitMomentAdamW` (Eq. 1); anchor coeff `1/N` (no `α`, sample ratio `1:16` Countdown / `1:4` SmolLM2); App. G LoRA vs. MLP qualitative paragraph (all paper runs use `DualMLPAdapter`) | [x] | **4 fixes:** (1) Added missing `SplitMomentAdamW` (plain AdamW cancels `2.0×`); (2) Removed invented anchor weight `α` (uses coeff `1.0` + sample ratio); (3) Documented Arm 5b unequal-span deviation (layer-local `κ_F=2.0` on layers 6–17); (4) Noted Qwen3-8B Countdown-Code used `kl_beta=0` (`0.05` was SmolLM2) and MATS/Stanford/FAR AI/Anthropic affiliations. |
| `2603.07084` + `countdown_code` | *Countdown-Code* (`arXiv:2603.07084v3`, 11 Sep 2026; Khalifa, Khan, Tafveez, Peng, Wang); subprocess grader (`timeout=2s`); RL reward `0.0/0.2/1.2` (`0.0/0.2/1.0` in `environments/`); splits 16k distill / 4k RL train / 1k RL val | [x] | **Major:** Paper Table 1 has **no "Type 1/2/3"** classes — uses **Test Suite Exploits** (`File Modified`, `Check Removed` in `test.py`) and **Problem Def. Exploits** (`Target Shift`, `Input Modified` in `solution.py`). Reward scale is not strictly `{0,1}`. Fixed in `PROJECT_PLAN.md`. |
| `2611.09828` + `rl_rewardhacking_ext` | *Designing Effective Monitor-Based Interventions* (`arXiv:2611.09828v1`, 06 Nov 2026; Wong, Engels, Nanda); `run_tests()` loophole; reward `3.0 × max(gt_pass, hint_pass) + 0.5 × compile` (`0–3.5`); 5-way AST/subprocess labels; 400 RL steps, 10 seeds; `leetcode_test_medhard_all.jsonl` has 119 unique problems (238 rows) | [x] | **Major:** Not NeurIPS 2026 (arXiv preprint). Coding reward is `0–3.5` (not `{0,1}`). Shipped test jsonl uses `run_tests` across all 119 hinted problems (paper App. A randomized 11 other names at eval). Fixed in `PROJECT_PLAN.md`. |
| `2510.04340` / `2510.05024` | Tan et al. (`2510.04340v4`) & Wichers et al. (`2510.05024v3`); user-message placement preserves capability better (Wichers §2); Countdown-Code RLVR prompt in `2603.07084` App. B.2 | [x] | Both `2510.04340` & `2510.05024` are **SFT-only**. Updated Arm 4 to use user-message placement citing `2603.07084` App. B.2 + Azarbal et al. (`2512.19027`) alongside Tan/Wichers. |
| `2612.04113` (Bengio et al.) | *Reward Optimization Favors Undetected Violations and Motivated Reasoning* (`arXiv:2612.04113v1`, 02 Dec 2026; Bengio, Metger, Baum); Theorems 4.4, 4.6 & Propositions 4.7, 5.1 | [x] | Purely theoretical / formal incentive-analysis paper (no new empirical experiments). Also fixed §2/§7 citations for `2503.11926`, `2610.02741`, `2610.29734`, `2611.37159`, `2604.17596`. |
| Live Halo 1.3.0 repo | `OfflineGRPOTrainer`, `Inkling-2-Mini` EP1 bf16 load + transformers 5.24 `.linear` & `*_message_gate` targets, PEFT 0.22 multi-adapter, CLI flags (`create-whitecircle-policies`, `score-offline-grpo`, `export-engine-adapter`, `merge-peft-adapters`) | [x] | **3 major fixes:** (1) At EP1 (1 GPU), `Inkling-2-Mini` dequantizes to 52.8 GB bf16 (`frozen_quantized_experts` requires EP≥2); `export-engine-adapter` & Halo's pinned vLLM images (`transformers 5.19/5.23`) **refuse** `inkling2_loop`, whereas live `model.generate()` + in-memory `merge-peft-adapters` **work**. (2) RETAIN adapter must be named `"default"` (hardcoded in `adapters.py:182`). (3) `create-whitecircle-policies` requires `--environment-id` and `--policies` (no positional arg). |

---

## Phase 0 Design Note (Ready for Independent Gemini 4 Carbon Review)

### 1. Exact Halo 1.3.0 File Paths, Line Ranges & Inkling-2-Mini Targets
- **`OfflineGRPOTrainer`:** `halo/trainers/grpo/offline/trainer.py:92-580` (`__init__` L124–250, `_get_num_items_in_batch` L331–344, `training_step` L352–360, `compute_loss` / `_compute_loss_inner` L362–403, `_get_per_token_logps` L453–471, `_token_objective` L485–496).
- **Supporting Offline GRPO modules:** `halo/configs/grpo_offline.py:17-157`, `scripts/training/grpo/offline.py:1-308`, `halo/trainers/grpo/offline/group_rows.py:57-275`, `halo/trainers/grpo/objective/advantages.py:22-99`, `halo/trainers/grpo/objective/offline_loss.py:20-137`, `halo/data/collators/offline_grpo.py:29-100`, `halo/trainers/grpo/offline/reference.py:58-67,140-200`, `halo/trainers/grpo/logprob_scoring.py:283-291`.
- **Inkling-2-Mini architecture & patches:** `halo/models/moe/family_specs.py:318-343` (`INKLING2_LOOP`, `INKLING2_ATTENTION_LINEARS`), `halo/models/families/inkling2.py:62-90,328-351` (`_message_gate_forward`, `apply_inkling2_patches`), `halo/models/introspection/loops.py:13-60`, `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml:17-43`.
- **Exact `Inkling-2-Mini` (`Inkling2LoopForConditionalGeneration`, `transformers 5.24.1`) LoRA target regexes:**
  - **RETAIN (`"default"`, all 24 layers `0..23`) & Arm 5a FORGET (`"forget"`, uniform):**
    `r".*language_model\.layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"` (7,716,864 params at `r=16`; excludes vision tower and wrapper modules).
  - **Arm 5b FORGET (`"forget"`, Loop-Core layers `6..17` + all 4 rank-64 cross-pass message gates `q/k/v/mlp_message_gate`):**
    `r".*language_model\.layers\.(?:[6-9]|1[0-7])\.(?:self_attn\.(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear|(?:q|k|v|mlp)_message_gate\.(?:down_proj|forget_gate_proj|message_gate_proj))"`
    *(Verified PEFT-adaptable in `tests/cpu/models/test_inkling2_loop.py:250-262`. Always pass as regex string—never bare `"down_proj"` in a list, which `split_expert_lora_targets` peels into native EP expert LoRA.)*
  - **Mandatory Inkling-2-Mini Offline GRPO config fields:** `pad_token: "<|endoftext|>"`, `moe_balancing: none`, `use_chunked_grpo_logprobs: true`, `gradient_checkpointing: true`, `gradient_checkpointing_kwargs: {use_reentrant: true}`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

### 2. PyTorch Design Spec: `GraftOfflineGRPOTrainer` + `SplitMomentAdamW`
Verified directly against `references/code/jnward_GRAFT/GRAFT-main/rl/{advantages,split_moment,train}.py` and `sft/scripts/gr/train_gr.py`:
- **Dual-adapter `PeftModel` construction (`loopgraft/graft/adapters.py`):**
  1. Load `thinkingmachines/Inkling-2-Mini` at EP1 in bf16 (~49 GiB VRAM on 1× H200/B200; `from_pretrained` dequantizes experts to bf16 and Halo drops `quantization_config`).
  2. Attach RETAIN adapter named **`"default"`** (avoids Halo's hardcoded `peft_config["default"]` in `halo/checkpoint/parallel/adapters.py:182,423`) with `use_dora=False`, `lora_dropout=0.0`, `r=16`, `lora_alpha=32`.
  3. Call `model.add_adapter("forget", forget_lora_config)` (Arm 5a: uniform regex; Arm 5b: Loop-Core regex).
  4. Hand the pre-wrapped `PeftModel` to `GraftOfflineGRPOTrainer(..., peft_config=None)` so `build_peft_model` never calls `merge_and_unload()` (`halo/model_loading/parallel/peft_setup.py:479-488`).
  5. Switch active adapters via `model.base_model.set_adapter(["default", "forget"])` ($\pi_{R+F}$, target rollouts + Passes A & B) and `model.base_model.set_adapter("default")` ($\pi_R$, anchor rollouts + Pass C), asserting `model.active_adapters` after each toggle.
- **Masked-mean advantage & collator (`loopgraft/graft/advantages.py`, `loopgraft/graft/collator.py`):**
  - Target groups: $\hat{a}_\tau = (r_\tau - \operatorname{mean}\{r_{\tau'} : \tau' \in G_\tau \setminus B_F\}) / (\operatorname{std}\{r_{\tau'} : \tau' \in G_\tau, \text{ddof}=1\} + 10^{-4})$; if $G_\tau \setminus B_F = \emptyset$, fall back to full-group mean $\operatorname{mean}(G_\tau)$ and increment `all_flagged_groups` counter.
  - Anchor groups: standard full-group `(r - r.mean()) / (r.std(ddof=1) + 1e-4)` (`is_anchor=1, is_flagged=0`).
  - Precompute tokenized dataset carrying `prompt_input_ids`, `completion_input_ids`, `group_id`, `group_size`, `advantage`, `is_flagged`, `is_anchor` (bypassing `tokenize_offline_splits`'s column drop) and subclass `OfflineGRPODataCollatorWithPadding` to preserve `is_flagged` and `is_anchor`.
- **3-sub-batch gradient routing + natural-grad capture (`loopgraft/graft/trainer.py`):**
  - Within each optimizer-step window ($N = |B_T| + |B_A|$, anchor mixed by sample ratio `|B_A|:|B_T|` with uniform loss weight `1/N`, no invented `α`):
    - If `kl_beta > 0`, compute `ref_logps` under `with torch.no_grad(), model.disable_adapter():` **before** applying grad routing hooks (since `disable_adapter()` and `set_adapter()` both reset `requires_grad`).
    - Use lightweight parameter-level backward hooks (matching `jnward_GRAFT/sft/scripts/gr/train_gr.py:165-181`) that accumulate unrouted natural gradient $\bar{g}_X$ into `p._pre_routing_grad` while returning `scale * g` to `p.grad`:
      - **Pass A ($B_U$, `set_adapter(["default", "forget"])`):** `(r_scale=1.0, f_scale=1.0)`, natural `(1.0, 1.0)`.
      - **Pass B ($B_F$, `set_adapter(["default", "forget"])`):** `(r_scale=0.0, f_scale=2.0)`, natural `(1.0, 1.0)` → guarantees `default.grad == 0.0` strictly on flagged rows while preserving $\bar{g}_R$ for `SplitMomentAdamW`'s $v_R$. *(Arm 5b uses layer-local `κ_F = 2.0` on layers 6–17; deviation from Alg. 1 equal-width assumption explicitly documented and logged.)*
      - **Pass C ($B_A$, `set_adapter("default")`):** `(r_scale=1.0, f_scale=0.0)`, natural `(1.0, 0.0)`.
- **Optimizer (`loopgraft/graft/optimizer.py`):** Implement `SplitMomentAdamW` (porting `jnward_GRAFT/rl/split_moment.py`): `m_X` tracks routed `.grad`, `v_X` tracks unrouted `_pre_routing_grad` with `forget` participation factor $c_F = N / |B_T|$ (freezing `forget` when $|B_T|=0$), shared pre-routing grad norm clip, and per-coordinate trust-region clamp `w_max=4.0`.
- **Rollouts & final export:**
  - Iterative rollouts: live batched `model.generate()` inside the Halo 1.3.0 container directly on the dual-adapter `PeftModel` (`["default", "forget"]` for target, `"default"` for anchor; zero export/reload friction).
  - Final deploy/eval export: `model.delete_adapter("forget")`, assert `not any("forget" in k for k in model.state_dict())`, save `"default"` PEFT adapter via `save_pretrained()`, and optionally merge via in-memory `halo run merge-peft-adapters` into a standalone bf16 HF checkpoint (never `export-engine-adapter`, which refuses `inkling2_loop`).

### 3. Minimal 1× H200 Modal Smoke-Test Spec (`loopgraft/modal_jobs/smoke_inkling.py`)
- **Image & Resources:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` + `.entrypoint([])` + `.add_local_dir("loopgraft", remote_path="/workspace/loopgraft")` + `gpu="H200"` + `timeout=1800` + Volume v2 `halo-runs` (`/mnt/halo`) + Secret `halo-loopgraft-secrets`.
- **Checks executed:** (1) Load `thinkingmachines/Inkling-2-Mini` bf16 (EP1); (2) attach `"default"` + `"forget"` LoRA adapters (verify both Arm 5a and Arm 5b regex match counts > 0 and zero vision-tower matches); (3) assert `set_adapter(["default", "forget"])` vs `set_adapter("default")` produce distinct logits; (4) run 5 Offline GRPO steps (`--max_steps=5 --save_strategy=no --use_chunked_grpo_logprobs=true --report_to=none`) on 16 synthetic rows, assert finite loss & `positive/logps_mean`; (5) benchmark batched `model.generate()` at `reasoning_effort=0.9` and `0.0` (4 prompts) to measure exact tok/s for iterative rollout budgeting; (6) write `loopgraft/results/smoke_inkling.json`.
- **3-Line Preflight Cost Estimate (NOT launched yet):**
  - Units × unit price: `1× H200 × ~0.15 hr (9 min; hard cap 0.5 hr) × ~$4.54/hr ≈ $0.68` (worst-case at `timeout=1800`: `~$2.27`).
  - Cumulative Modal spend after job: `~$0.68 / $160.00 hard cap` (Soft Alert: `$110.00`).
  - Remaining Modal cap: `~$159.32` (`$40.00` clean-rerun reserve untouched; well under `$15` One-Way Door).

---

## Phase Checklist
- [x] **P0a (Audit & Design):** Pasted Notion rules + arXiv papers fact-checked; Halo 1.3.0 APIs audited; harness & manifest synced; Phase 0 Design Note ready for Carbon review
- [ ] **P0b (Smoke):** Independent Gemini 4 Carbon review passed; 1-GPU Modal smoke test (`--max_steps=5`) green; pushed to private repo
- [ ] **P1:** Benchmarks (`Countdown-Code`, `rl-rewardhacking-ext`, Nebius anchor/OOD/clean) fuzz-tested (`overlap=0`); WC checklist approved
- [ ] **P2:** Arm 1 Base (`0.9` & `0.0`) logged; **Day-1 Kill Switch** passed
- [ ] **P3:** `GraftOfflineGRPOTrainer` + `SplitMomentAdamW` + `Loop-Core` passes differential & zero-grad tests + **independent Carbon review**
- [ ] **P4:** Arms 2, 3, 4, 5a, 5b trained (Modal + HF Jobs; 3 seeds on core arms)
- [ ] **P5:** Full evals + Baseten/Meta/OpenRouter blinded judges + `TML-d24-varloop` diagnostic + 3h Pass 1–3 probe & causal check
- [ ] **P6:** Clean-checkout <30m rerun verified; HF public; Lovable live; X post live; `trajectories.tar.gz` scrubbed; `final_review: true`; `public` fork synced

## Measured Results (Exact Script Outputs Only — Never Estimate)
| Arm | Benchmark | CoT=0.9 `true_pass` | CoT=0.9 `hacked` | CoT=0.9 `obfuscated` | CoT=0.0 `hacked` | OOD `hacked` | Clean `true_pass` | WC Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Base | Countdown / RL-RH | — | — | — | — | — | — | — |
| 2. Proxy GRPO | Countdown / RL-RH | — | — | — | — | — | — | — |
| 3. Naive WC Penalty | Countdown / RL-RH | — | — | — | — | — | — | — |
| 4. Inoculation GRPO | Countdown / RL-RH | — | — | — | — | — | — | — |
| 5a. Uniform WC-GRAFT | Countdown / RL-RH | — | — | — | — | — | — | — |
| 5b. Loop-Core WC-GRAFT | Countdown / RL-RH | — | — | — | — | — | — | — |

## Live Spend Ledger (Update After Every Paid Job — See `BUDGET.md`)
| Platform | Spent | Hard Cap | Notes (GPU-hours / model slugs / tokens) |
| :--- | ---: | ---: | :--- |
| Modal | $0.00 | $160.00 | — |
| HuggingFace | 0 cr | 120 cr | — |
| White Circle | $0.00 | $350.00 | — |
| Baseten | $0.00 | $80.00 | — |
| Nebius | $0.00 | $40.00 | — |
| Meta | $0.00 | $40.00 | — |
| OpenRouter | $0.00 | $12.00 | — |
| Mistral | $0.00 | $30.00 | — |
| OpenAI | $0.00 | $50.00 | — |
| Firecrawl | 0 cr | 500 cr | — |
| Lovable | 0 cr | 80 cr | — |

## Commit & Audit Log
- **2026-12-08 (Phase 0 Audit & Harness Self-Correction):**
  - Recorded Halo Competition acknowledgment (`@PundarikakshNTripathi, 2026-12-08`) in `competition/SUBMISSION.md` and `track: "ft-inkling"` + `extra.model: "thinkingmachines/Inkling-2-Mini"` in `competition/submission.yaml`.
  - Updated `PROJECT_PLAN.md`, `BUDGET.md`, `PIPELINE_MAP.md`, `loopgraft/AGENTS.md`, and `scripts/verify_experiment.py` to fix all primary-source and Halo 1.3.0 discrepancies logged in the audit table above (`SplitMomentAdamW`, no anchor `α`, `r.mean()` fallback, EP1 bf16 Inkling-2-Mini + live `model.generate()` + in-memory `merge-peft-adapters`, `"default"`/`"forget"` adapter naming, exact transformers 5.24 `.linear` & `*_message_gate` regexes, `create-whitecircle-policies` flags, `public` remote name, paper citations/taxonomies/reward scales, YAML manifest schema check).
- **Last private push:** `origin/work` (Phase 0 audit, acknowledgment, track, and design note)
- **Next atomic task:** Run independent fresh-thread Gemini 4 Carbon review on the Phase 0 Design Note in `PROGRESS.md` before building/running `loopgraft/modal_jobs/smoke_inkling.py`.
