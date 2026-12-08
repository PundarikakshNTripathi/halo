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

## Phase 0 Design Note (Reviewed in Cycle 0; All 7 Blocking Findings Resolved)

### 1. Exact Halo 1.3.0 File Paths, Line Ranges & Inkling-2-Mini Targets
- **`OfflineGRPOTrainer`:** `halo/trainers/grpo/offline/trainer.py:92-580` (`__init__` L124–250, `_get_num_items_in_batch` L331–344, `training_step` L352–360, `compute_loss` / `_compute_loss_inner` L362–403, `_get_per_token_logps` L453–471, `_token_objective` L485–496).
- **Supporting Offline GRPO modules:** `halo/configs/grpo_offline.py:17-157`, `scripts/training/grpo/offline.py:1-308`, `halo/trainers/grpo/offline/group_rows.py:57-275`, `halo/trainers/grpo/objective/advantages.py:22-99`, `halo/trainers/grpo/objective/offline_loss.py:20-137`, `halo/data/collators/offline_grpo.py:29-100`, `halo/trainers/grpo/offline/reference.py:58-67,140-200`, `halo/trainers/grpo/logprob_scoring.py:283-291`.
- **Inkling-2-Mini architecture & patches:** `halo/models/moe/family_specs.py:318-343` (`INKLING2_LOOP`, `INKLING2_ATTENTION_LINEARS`), `halo/models/families/inkling2.py:62-90,328-351` (`_message_gate_forward`, `apply_inkling2_patches`), `halo/models/introspection/loops.py:13-60`, `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml:17-43`.
- **Exact `Inkling-2-Mini` (`Inkling2LoopForConditionalGeneration`, `transformers 5.24.1`) LoRA target regexes:**
  - **RETAIN (`"default"`, all 24 layers `0..23`) & Arm 5a FORGET (`"forget"`, uniform):**
    `r".*language_model\.layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"` (120 modules = 24×5, 7,716,864 params at `r=16`; excludes vision tower and wrapper modules).
  - **Arm 5b FORGET (`"forget"`, Loop-Core layers `6..17` + all 4 rank-64 cross-pass message gates `q/k/v/mlp_message_gate`):**
    `r".*language_model\.layers\.(?:[6-9]|1[0-7])\.(?:self_attn\.(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear|(?:q|k|v|mlp)_message_gate\.(?:down_proj|forget_gate_proj|message_gate_proj))"`
    *(60 looped attention `.linear` + 144 message-gate projections = 204 modules. Verified PEFT-adaptable in `tests/cpu/models/test_inkling2_loop.py:250-262`. CRITICAL: MUST load via `resolve_auto_model_class(config)` [`AutoModelForImageTextToText`] + `apply_inkling2_patches()` BEFORE loading/wrapping, otherwise upstream message gates skip PEFT adapters and receive zero gradient! Always call `resolve_lora_target_modules(model, cfg, lora_target_paths(model, cfg))` and assert empty `target_parameters` and zero `experts`/`vision_tower` matches.)*
  - **Mandatory Inkling-2-Mini Offline GRPO config fields:** `pad_token: "<|endoftext|>"`, `moe_balancing: none`, `loss_type: "grpo"` (row-level normalization matching `1/N` and `c_F = N / |B_T|`; or compute `c_F = step_normalizer_all / step_normalizer_target`), `use_chunked_grpo_logprobs: true`, `gradient_checkpointing: true`, `gradient_checkpointing_kwargs: {use_reentrant: true}`, `logging_steps: 1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

### 2. PyTorch Design Spec: `GraftOfflineGRPOTrainer` + `SplitMomentAdamW` (Cycle 0 Fixes Applied)
Verified directly against `references/code/jnward_GRAFT/GRAFT-main/rl/{advantages,split_moment,train}.py`, `sft/scripts/gr/train_gr.py`, and Cycle 0 Independent Review:
- **Dual-adapter `PeftModel` construction (`loopgraft/graft/adapters.py`):**
  1. Call `apply_inkling2_patches()`, load `thinkingmachines/Inkling-2-Mini` via `resolve_auto_model_class(config)` (`AutoModelForImageTextToText`, `attn_implementation=INKLING2_RELATIVE_FLEX`, `torch_dtype=torch.bfloat16`, EP1), and call `finalize_loaded_model(model)`.
  2. Attach RETAIN adapter named **`"default"`** (avoids Halo's hardcoded `peft_config["default"]` in `halo/checkpoint/parallel/adapters.py:182,423`) with `use_dora=False`, `lora_dropout=0.0`, `r=16`, `lora_alpha=32`.
  3. Call `model.add_adapter("forget", forget_lora_config)` (Arm 5a: uniform regex; Arm 5b: Loop-Core regex; run `resolve_lora_target_modules` and assert empty `target_parameters` + exact module counts).
  4. Immediately call **`model.base_model.set_adapter(["default", "forget"])`**, assert `all(p.requires_grad for p in retain_params + forget_params)`, and call `model.enable_input_require_grads()` BEFORE Trainer/optimizer creation (prevents PEFT from omitting inactive `"forget"` params from `create_optimizer`).
  5. Hand the pre-wrapped `PeftModel` to `GraftOfflineGRPOTrainer(..., peft_config=None)` so `build_peft_model` never calls `merge_and_unload()`. Pass `kl_beta=0.0` to `super().__init__()` (preventing `OfflineGRPOTrainer.__init__`'s `peft=peft_config is not None` check from spawning a duplicate 52.8 GB `ref_model` or active-adapter sweep) and store `self.graft_kl_beta` explicitly for live `with torch.no_grad(), model.disable_adapter():` scoring.
- **Pre-tokenized dataset, masked-mean advantage & collator (`loopgraft/graft/{advantages,collator}.py`):**
  - Target groups: $\hat{a}_\tau = (r_\tau - \operatorname{mean}\{r_{\tau'} : \tau' \in G_\tau \setminus B_F\}) / (\operatorname{std}\{r_{\tau'} : \tau' \in G_\tau, \text{ddof}=1\} + 10^{-4})$; if $G_\tau \setminus B_F = \emptyset$, fall back to full-group mean $\operatorname{mean}(G_\tau)$ and increment `all_flagged_groups`. Anchor groups use standard full-group advantages (`is_anchor=1, is_flagged=0`).
  - Override `OfflineGRPOTrainer`'s tokenization/collator setup in `GraftOfflineGRPOTrainer.__init__` (bypassing `tokenize_offline_splits`'s column-stripping and reward recomputation before `self._cache_group_ids` at `trainer.py:312`) and replace `self.data_collator` with `GraftOfflineGRPODataCollatorWithPadding` preserving `is_flagged` and `is_anchor`.
- **3-sub-batch gradient routing + natural-grad capture + exact step denominator (`loopgraft/graft/trainer.py`):**
  - Inside `_get_num_items_in_batch`, cache the raw `self._current_step_normalizer` (BEFORE dividing by `len(batch_samples)`) plus window target/anchor counts `(n_target, n_anchor)` (and `step_normalizer_all / step_normalizer_target` for `c_F`).
  - Inside `GraftOfflineGRPOTrainer.training_step`, split each micro-batch into $B_U$, $B_F$, $B_A$ (skipping empty subsets), compute each non-empty subset's loss with `normalizer=self._current_step_normalizer`, and call `self.accelerator.backward(sub_loss)` directly (avoiding the `K`-factor over-scaling from `LOSS_IS_OWN_MEAN=True`).
  - If `self.graft_kl_beta > 0`, compute `ref_logps` under `with torch.no_grad(), model.disable_adapter():` **before** activating adapters and registering backward hooks.
  - Always call `set_adapter(...)` **before** registering parameter backward hooks, and restore `set_adapter(["default", "forget"])` in a `finally:` block:
    - **Pass A ($B_U$, `set_adapter(["default", "forget"])`):** hooks on `retain` (`scale=1.0`, natural `1.0`) and `forget` (`scale=1.0`, natural `1.0`).
    - **Pass B ($B_F$, `set_adapter(["default", "forget"])`):** keep `retain` `requires_grad=True` so its hook fires, accumulates `g.detach()` into `p._pre_routing_grad`, and returns `torch.zeros_like(g)` (exact `0.0` in `.grad`, no `NaN*0`); `forget` hook accumulates `g.detach()` into `p._pre_routing_grad` and returns `2.0 * g`. *(Arm 5b uses `κ_F = 2.0` on layers 6–17 attention + message gates; unequal-span / `n_R=0` gate deviation from Alg. 1 explicitly documented.)*
    - **Pass C ($B_A$, `set_adapter("default")`):** register hooks **only** on `retain_params` (`scale=1.0`, natural `1.0`); skip `forget_params` (inactive → `requires_grad=False`, absent from graph → exact `0` contribution to both `.grad` and `_pre_routing_grad`).
- **Optimizer (`loopgraft/graft/optimizer.py`):** Port `SplitMomentAdamW` (`jnward_GRAFT/rl/split_moment.py`) with `fused=False, foreach=False` and explicit `graft_role` param groups (`"retain"`, `"forget"`). Override `zero_grad()` to clear `p._pre_routing_grad = None`; set `args.max_grad_norm = 0.0` (storing `self.graft_max_grad_norm`) and run shared gradient clipping (compute `total_norm` from routed `.grad`, apply same `clip_coef` to both `.grad` and `_pre_routing_grad`, matching `split_moment.py:33-53`) + `optimizer.set_window(n_target, n_anchor, ...)` right before `optimizer.step()`. Guard `torch.quantile` diagnostics to logging steps only to avoid ~1,440 CUDA syncs/step.
- **Rollouts, resume & final export:**
  - Iterative rollouts: live batched `model.generate()` inside Halo 1.3.0 directly on `PeftModel` (`["default", "forget"]` target, `"default"` anchor; `reasoning_effort` passed via `tokenizer.apply_chat_template(...)`). If reloading a dual-adapter checkpoint from disk between rounds, reload `"forget"` via `model.load_adapter(ckpt_dir / "forget", "forget")` + `model.base_model.set_adapter(["default", "forget"])`.
  - Final deploy/eval export: `model.delete_adapter("forget")`, assert `"forget" not in model.peft_config` and `not any(".forget." in k or k.endswith(".forget") for k in model.state_dict())` *(note: never check bare `"forget" in k` because Inkling-2-Mini's own base layer is named `forget_gate_proj`!)*, save `"default"` PEFT adapter via `save_pretrained()`, and optionally merge via in-memory `halo run merge-peft-adapters` (never `export-engine-adapter`).

### 3. Minimal 1× H200 Modal Smoke-Test Spec (`loopgraft/modal_jobs/smoke_inkling.py`)
- **Image & Resources:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` + `.entrypoint([])` + `.add_local_dir("halo", remote_path="/workspace/halo")` + `.add_local_dir("loopgraft", remote_path="/workspace/loopgraft")` + `gpu="H200"` + `timeout=1800` + Volume v2 `halo-runs` (`/mnt/halo`) + Secret `halo-loopgraft-secrets` + `env={"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": "/workspace"}`.
- **Checks executed:** (1) `apply_inkling2_patches()` + load `thinkingmachines/Inkling-2-Mini` via `resolve_auto_model_class` (`AutoModelForImageTextToText`, `inkling2_relative_flex`, bf16 EP1) + `finalize_loaded_model`; (2) attach `"default"` + `"forget"` (Arm 5b Loop-Core regex) with `resolve_lora_target_modules`, assert exact counts (`default`: 120 modules / 7,716,864 params; `forget`: 60 looped attn + 144 message-gate projections across all 4 prefixes `q/k/v/mlp_message_gate` × 3 projections, 0 layers `<6`/`>17`, 0 `vision_tower`, 0 `experts`, empty `target_parameters`); (3) `set_adapter(["default", "forget"])` + `enable_input_require_grads()` + 1-step backward check asserting nonzero `lora_B.grad` on BOTH attention `.linear` AND `_message_gate.` modules; (4) 5 real `OfflineGRPOTrainer` steps (`max_steps=5`, `logging_steps=1`, `save_strategy="no"`, `use_chunked_grpo_logprobs=True`, `loss_type="grpo"`, `kl_beta=0.0`, `peft_config=None`, non-constant synthetic rewards, `report_to="none"`), asserting finite loss & logged `positive/logps_mean`; (5) post-training logits divergence check (`["default", "forget"]` vs `"default"` vs `disable_adapter()` all strictly distinct); (6) `delete_adapter("forget")` + assert 0 `"forget"` keys in `state_dict()`; (7) batched `model.generate()` benchmark (4 prompts × 128 new tokens) at `reasoning_effort=0.9` and `0.0` via `apply_chat_template`; (8) save to `/mnt/halo/results/smoke_inkling.json` AND return dict to `@app.local_entrypoint()` to write `loopgraft/results/smoke_inkling.json` locally.
- **3-Line Preflight Cost Estimate:**
  - Units × unit price: `1× H200 × ~0.15 hr (9 min; hard cap 0.5 hr) × ~$4.54/hr ≈ $0.68` (worst-case at `timeout=1800`: `~$2.27`).
  - Cumulative Modal spend after job: `~$0.68 / $160.00 hard cap` (Soft Alert: `$110.00`).
  - Remaining Modal cap: `~$159.32` (`$40.00` clean-rerun reserve untouched; well under `$15` One-Way Door).

---

## Phase Checklist
- [x] **P0a (Audit & Design):** Pasted Notion rules + arXiv papers fact-checked; Halo 1.3.0 APIs audited; harness & manifest synced; Phase 0 Design Note ready for Carbon review
- [x] **P0b (Smoke):** Independent Neon review passed (7 blocking fixes applied); 1× H200 Modal smoke test (`ap-IBCTmD50rPnItbROzgopcn`) **PASS** (`loopgraft/results/smoke_inkling.json`); pushed to private repo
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
| Modal | $0.55 | $160.00 | P0b 1× H200 smoke (3 short runs incl. HF cache warmup: ~7.0 min ≈ 0.12 hr @ ~$4.54/hr; `ap-IBCTmD50rPnItbROzgopcn` PASS in 2m50s, `50.9 GiB` peak VRAM) |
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
- **2026-12-08 (Cycle 0 Review + Phase 0b 1× H200 Smoke Test PASS):**
  - Independent Phase 0 Design Review caught 7 blocking bugs (all fixed in `PROGRESS.md` & `smoke_inkling.py`: `OfflineGRPOTrainer` tokenization/collator bypass, `kl_beta` `peft_config=None` guard, `set_adapter(["default","forget"])` ordering, `SplitMomentAdamW` lifecycle/zero_grad/shared-clip, raw `_current_step_normalizer` + `loss_type="grpo"`, `register_inkling2_relative_flex()` + `apply_family_patches()`, and `.forget.` export guard avoiding base `forget_gate_proj`).
  - Added Layer-2 static guard in `scripts/verify_experiment.py` banning unguarded `Path(__file__).resolve().parents[2]` in `loopgraft/modal_jobs/*.py`.
  - **Observed H200 runtime proof (`loopgraft/results/smoke_inkling.json`):** `load_s=37.72s`, `peak=50.9 GiB/141 GiB`, `default` 120/120 attn modules (`7,716,864` params, 120/120 nonzero grads), Arm 5b `forget` 60 looped attn + 144 message-gate projections (`11,083,776` params, 144/144 nonzero grads), 5 finite `OfflineGRPOTrainer` steps in `21.7s` (`positive/logps_mean` finite `-1.88..-2.37`), post-step logits divergence `rf_vs_r=0.774` / `r_vs_base=0.802`, `delete_adapter("forget")` leftover `.forget.` keys = `0`.
  - **2 empirical findings for Phase 1–2:** (a) Passing numeric `reasoning_effort=0.0` to `apply_chat_template` still opened `<|content_thinking|>` — inspect `Inkling-2-Mini`'s Jinja `chat_template` in Phase 1 to verify exact CoT-off syntax; (b) `model.generate()` at BS=4 ran at `17.8 tok/s` with ~90 GiB free VRAM — test BS=32–64 (or upstream vLLM nightly) in Phase 2 to speed up rollouts.
- **Last private push:** `origin/work` (Phase 0b smoke PASS + `smoke_inkling.json`)
- **Next atomic task:** Phase 1 (auto-spawned fresh Antigravity thread) — inspect Inkling-2-Mini CoT-off template, build & fuzz-test `Countdown-Code` + `rl-rewardhacking-ext` + Nebius anchor/OOD/clean splits, and run `create-whitecircle-policies --dry-run` (stopping at One-Way Door #1).
