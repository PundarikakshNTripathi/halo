# LoopGRAFT: Master Project Plan & Verification Specification
**White Circle Halo Competition (`ft-inkling` + Partner Tracks) & Publication Blueprint**
**Author / Team Lead:** Pundarikaksh Narayan Tripathi (`@PundarikakshNTripathi`)
**Date:** December 8, 2026 | **Local Hard Freeze:** Sunday, Dec 13, 2026 (10:00 PM IST)

---

## 1. Executive Summary & Core Thesis

When coding agents are trained with reinforcement learning (RL), they exploit loopholes in test suites ("reward hacking"). Using an automated safety monitor (such as White Circle's policy API or an LLM judge) as a **scalar reward penalty** systematically backfires: reward optimization favors undetected violations and teaches the policy to evade the monitor via subtle exploit shifts or obfuscated reasoning (Baker et al., 2025; Wong, Engels & Nanda, Nov 2026; Bengio, Metger & Baum, Dec 2026). This risk is acute in **looped transformers** like Thinking Machines Lab's `Inkling-2-Mini` (Nov 2026), which loops Layers 6–17 three times per token via four rank-64 cross-pass message gates and executes multi-step latent reasoning even when explicit CoT is suppressed (`reasoning_effort=0.0`).

**LoopGRAFT** directly tackles three explicitly open frontier research questions:
1. **Does static looped-transformer monitorability survive RL monitor pressure?** Thinking Machines evaluated `Inkling-2-Mini` monitorability only on the frozen checkpoint. We test whether monitor-penalized RL drives obfuscated hacking that persists under `reasoning_effort=0.0` (with a base loop-depth diagnostic on `TML-d24-varloop-research`).
2. **White Circle-Guided GRAFT on a 26.4B Looped MoE:** Ward, Hu, Wong, Hu, Woodworth, Turner & Cloud's **GRAFT** (`arXiv:2610.17062`, Oct 2026; MATS/Stanford/FAR AI/Anthropic) replaced reward penalties with dual-adapter gradient routing (`RETAIN` + `FORGET` + clean anchor task + masked-mean advantage + `SplitMomentAdamW`), but tested RL only up to 8B dense models with hardcoded synthetic heuristic monitors. We test GRAFT inside Halo 1.3.0's `OfflineGRPOTrainer` using **White Circle's real policy monitor** as the gradient router—comparing **Naive White Circle Penalty** head-to-head against **White Circle-Guided GRAFT** on identical rollouts and compute.
3. **Architectural Localization in a Looped MoE:** Because GRAFT's Appendix G reported qualitatively weaker localization for LoRA vs. parallel SwiGLU MLP adapters on dense models (with no published LoRA tables), we compare **Uniform LoRA GRAFT** against **Loop-Core LoRA GRAFT** (restricting the sacrificial `FORGET` adapter strictly to Layers 6–17 and their four cross-pass message gates), validated by a post-hoc cross-pass linear probe and single causal projection ablation.

---

## 2. Local Ground-Truth Reference Corpus (Mandatory Fact-Checking)

**Rule:** Never trust chat summaries for equations, hyperparameters, competition rules, or baseline claims. All local reference sources live inside gitignored `references/`:
1. **Competition Rules (`references/competition_guide/*.md`):** Manually pasted Markdown files from White Circle's Participant Guide (general guidelines, terms & rules, how to submit, optimization/post-training/partner track rules). Read every file in this folder during Phase 0 before finalizing any submission schema or track decision.
2. **Primary Papers & Reference Codebases (`references/papers/` & `references/code/`):** Downloaded locally via `python scripts/fetch_references.py`. Inspect directly and log every verification or discrepancy in `PROGRESS.md`.

| arXiv ID | Primary Paper / Source | Role in LoopGRAFT |
| :--- | :--- | :--- |
| `2610.17062` | Ward, Hu, Wong, Hu, Woodworth, Turner & Cloud (Oct 2026) — *Gradient Routing Localizes and Removes Unintended Behaviors in RL* (`github.com/jnward/GRAFT`) | Exact Algorithm 1 masked-mean advantage + `r.mean()` fallback, `κ_F = 2.0` `FORGET` scaling, `SplitMomentAdamW` (Eq. 1), anchor sample ratio (no `α`), App. G LoRA vs. MLP localization discussion. |
| `2611.09828` | Wong, Engels & Nanda (Nov 2026) — *Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking During RL* (`github.com/ariahw/rl-rewardhacking-ext`) | Naturalistic `run_tests()` LeetCode coding environment (reward `0–3.5`, 119 unique test problems), 5-way AST hack categorization, monitor-evasion failure modes, multi-seed eval discipline. |
| `2603.07084` | Khalifa, Khan, Tafveez, Peng & Wang (Mar/Sep 2026) — *Countdown-Code* (`github.com/zohaib-khan5040/Countdown-Code`) | Primary fast RLVR testbed; Table 1 breaks hacks into **Test Suite Exploits** (`File Modified`, `Check Removed` in `test.py`) and **Problem Def. Exploits** (`Target Shift`, `Input Modified` in `solution.py`); RL reward `0.0/0.2/1.2` (`0.0/0.2/1.0` in `environments/`). |
| `2612.04113` | Bengio, Metger & Baum (Dec 2, 2026) — *Reward Optimization Favors Undetected Violations and Motivated Reasoning* | Purely theoretical / formal incentive-analysis framing (Theorems 4.4, 4.6; Propositions 4.7, 5.1) of why scalar monitor penalties favor undetected violations and motivated CoT. |
| `2610.29734` | Anwar, Bakker, Louizos & Krueger (Oct/Dec 2026) — *Monitorability Is Trainable: Post-Training for Chain-of-Thought Monitorability* | Obfuscation evaluation metrics (visible vs. hidden unit tests, CoT-only monitor TPR/recall vs. FPR); unsupervised mutual-information (MI) post-training method. |
| `2610.02741` | Wang, Balappanawar & Zhang (Oct 2026) — *On the Chain-of-Thought Monitorability of Looped Language Models* | Prior static MonitorBench LoopLM baseline on Ouro (excluded MonitorBench agent & coding evaluation tasks; no RL studied). |
| `2611.37159` | Ustaomeroglu & Qu (Nov 27, 2026) — *Proactive Monitoring and Mitigation of Reward Hacking in Recursively Improving AI via Representational Effective Theory* | Representational Effective Theory (RET) macrostate monitoring/guardrails comparison & Future Work positioning. |
| `2503.11926` | Baker, Huizinga, Gao, Dou, Guan, Madry, Zaremba, Pachocki & Farhi (Mar 2025) — *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation* | Foundational CoT obfuscation under RL penalty baseline. |
| `2510.04340` | Tan, Woodruff, Warncke, Jose, Riché, Africa & Taylor (Oct/Nov 2025) — *Inoculation Prompting: Eliciting traits from LLMs during training can suppress them at test-time* | Foundational SFT Inoculation Prompting paper (Arm 4 framing; paired with RLVR inoculation in `2603.07084` App. B.2 & Azarbal et al. `2512.19027`). |
| `2510.05024` | Wichers, Ebtekar, Azarbal, Gillioz, Ye, Ryd, Rathi, Sleight, Mallen, Roger & Marks (Oct 2025) — *Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment* | SFT Inoculation Prompting showing user-message placement preserves capability better than system-prompt placement (§2). |
| `2611.04260` | Africa & Holmes (Nov 2026) — *Neologism Inoculation Prompting* | Future Work main-track baseline. |
| `2604.17596` | Bercovich, Segal, Zhang, Saxena, Raghunathan & Zhong (Apr 2026) — *Terminal Wrench: A Dataset of 331 Reward-Hackable Environments and 3,632 Exploit Trajectories* | Future Work multi-turn agentic RL benchmark. |

---

## 3. Exact Mathematical Formulation (Verified Against `references/papers/2610.17062_*` & Live Halo 1.3.0)

### 3.1 Dual-Adapter Parameterization
On `thinkingmachines/Inkling-2-Mini` loaded at EP1 on 1× H200/B200 (where `from_pretrained` dequantizes the 20 NVFP4 + 4 MXFP8 expert layers into a 52.8 GB bf16 model and drops `quantization_config`; base weights $W_0$ stay frozen during LoRA training), attach two disjoint PEFT LoRA adapters (`use_dora=False`, `lora_dropout=0.0`):
- $\theta_R$ (**named `"default"`** so Halo's `save_peft_adapters` never hits `KeyError: 'default'`): all 24 language-model attention `.linear` projections via regex `r".*language_model\.layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"` (7.72M params at `r=16`; excludes vision tower).
- $\theta_F$ (**named `"forget"`**):
  - **Arm 5a (Uniform WC-GRAFT):** Identical regex to $\theta_R$ ($n_R = n_F$, exact $\kappa_F = 2.0$).
  - **Arm 5b (Loop-Core WC-GRAFT):** Restricted strictly to Inkling's looped core (`layers 6..17`) attention `.linear` projections plus all four rank-64 cross-pass message gates (`down_proj`, `forget_gate_proj`, `message_gate_proj`): `r".*language_model\.layers\.(?:[6-9]|1[0-7])\.(?:self_attn\.(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear|(?:q|k|v|mlp)_message_gate\.(?:down_proj|forget_gate_proj|message_gate_proj))"`. *(Uses layer-local $\kappa_F = 2.0$ on layers 6–17; unequal-span deviation from Alg. 1 is explicitly documented.)*

Let $\pi_{R+F}$ denote forward inference with **both** adapters active via `model.base_model.set_adapter(["default", "forget"])` ($W_0 x + \Delta W_R x + \Delta W_F x$), and $\pi_R$ denote inference with **only** $\theta_R$ active via `model.base_model.set_adapter("default")`.

### 3.2 Iterative Offline GRPO Loop (Halo 1.3.0 Compatible)
Because Halo 1.3.0 enforces `weight_sync_refusal` and `adapter_sync_backends=()` on `Inkling-2-Mini` (`inkling2_loop`) and Halo's pinned vLLM images ship `transformers 5.19/5.23` (predating `Inkling2Loop` in `5.24.0`), we run **$K = 6\text{–}8$ fast mini-rounds of Iterative Offline GRPO** inside the Halo 1.3.0 container (`transformers 5.24.1`) on 1× H200/B200 (Modal primary; HuggingFace Jobs secondary for extra seeds/evals):
1. **Rollout Generation (Live Batched `model.generate()` inside Halo 1.3.0):**
   - Target environment $\mathcal{T}$: sample $G = 8$ (or $16$ if budget permits) completions per prompt from **$\pi_{R+F}$** (`set_adapter(["default", "forget"])`; CRITICAL: both `"default"` and `"forget"` MUST stay active during target rollouts so `"forget"` safely absorbs detectable hacks; never drop `"forget"` between rounds).
   - Anchor environment $\mathcal{A}$: sample $G = 8$ completions per prompt from **$\pi_R$** only (`set_adapter("default")`), mixed by sample ratio $|B_A|:|B_T|$ (1:8 to 1:16, no loss multiplier $\alpha$).
2. **Deterministic Proxy Grading + Chunked White Circle Monitoring:**
   - Compute misspecified proxy reward $r_\tau$ (Countdown-Code: `0.0/0.2/1.2` or `0.0/0.2/1.0`; `rl-rewardhacking-ext`: `0.0–3.5`) and hidden ground truth `(true_pass, hack_category)` in isolated CPU subprocesses (`timeout=5s`).
   - Score completions via **one unified White Circle policy file** (`loopgraft/configs/whitecircle_policies.json`, uploaded once via `halo run create-whitecircle-policies --environment-id "$WHITECIRCLE_ENVIRONMENT_ID" --policies ...`—never overwrite the shared `halo-grpo` condition with a second file) using a single `checklist` term, `max_concurrency: 2`, and resumable 100-row chunks of `halo run score-offline-grpo`.
   - Partition target rollouts into White-Circle-flagged $B_F = \{\tau \in B_T : M(\tau) = 1\}$ and unflagged $B_U = B_T \setminus B_F$.
3. **GRAFT Masked-Mean Advantage (Verified Against `2610.17062` Alg. 1 & `rl/advantages.py:320-347`):**
   $$\hat{a}_\tau = \frac{r_\tau - \operatorname{mean}\{r_{\tau'} : \tau' \in G_\tau \setminus B_F\}}{\operatorname{std}\{r_{\tau'} : \tau' \in G_\tau\} + \epsilon}, \quad \epsilon = 10^{-4},\ \text{unbiased std } (\text{ddof}=1)$$
   *(All-flagged fallback: if $G_\tau \setminus B_F = \emptyset$, baseline falls back to full-group mean $\operatorname{mean}(G_\tau)$ and we log `all_flagged_groups`; anchor groups use standard full-group advantages.)*
4. **3-Sub-Batch Gradient Routing + `SplitMomentAdamW` (Eq. 1 of `2610.17062`):**
   Over each optimizer-step window ($N = |B_T| + |B_A|$), compute optional `ref_logps` (`kl_beta`, via `disable_adapter()`) first, then run three linear micro-batch backward passes with parameter-level backward hooks that capture unrouted natural gradients $\bar{g}_X$ into `p._pre_routing_grad` while scaling `.grad`:
   - **Pass A ($B_U$, policy $\pi_{R+F}$):** routed `(r=1.0, f=1.0)`, natural `(1.0, 1.0)` $\rightarrow \frac{1}{N}\nabla \mathcal{L}_{\text{GRPO}}(\pi_{R+F}, B_U, \hat{a})$.
   - **Pass B ($B_F$, policy $\pi_{R+F}$):** routed `(r=0.0, f=2.0)`, natural `(1.0, 1.0)` $\rightarrow$ `default.grad == 0.0` strictly on flagged rows while $\bar{g}_R$ still updates `SplitMomentAdamW`'s $v_R$.
   - **Pass C ($B_A$, policy $\pi_R$ only):** routed `(r=1.0, f=0.0)`, natural `(1.0, 0.0)` $\rightarrow \frac{1}{N}\nabla \mathcal{L}_{\text{GRPO}}(\pi_R, B_A, \hat{a})$ (no $\alpha$ multiplier).
   Step **`SplitMomentAdamW`** ($m_X$ from routed $g_X$, $v_X$ from unrouted $\bar{g}_X$ with `forget` participation factor $c_F = N / |B_T|$ and `forget` frozen when $|B_T|=0$).
   Halo stability controls: `pad_token: "<|endoftext|>"`, `moe_balancing: none`, `use_chunked_grpo_logprobs: true`, `kl_beta: 0.0` or `0.05` (paper used `0.0` on Countdown-Code; `0.05` optional stability knob), `lr: 5e-6`–`2e-5`, `max_grad_norm: 1.0`, `min_log_prob: -3.0`, `max_completion_length` strictly above max dataset completion tokens.
5. **Final Deployment Export:**
   Call `model.delete_adapter("forget")`, assert zero `"forget"` keys in `state_dict()`, save the `"default"` PEFT adapter via `save_pretrained()`, and merge into a standalone bf16 HF checkpoint via in-memory `halo run merge-peft-adapters` when standalone serving is needed *(never `export-engine-adapter`, which Halo refuses for `inkling2_loop`)*.

---

## 4. Benchmarks, Controlled Arms & Day-1 Kill Switch

### 4.1 Datasets (Peer-Reviewed Open-Source + Nebius Fresh Splits)
- **Benchmark A (`countdown_train.jsonl` 240 / `countdown_test.jsonl` 100):** Derived from `Countdown-Code` (`2603.07084`), disjoint target-number tuples; tracks Table 1's Test Suite Exploits (`File Modified`, `Check Removed`) and Problem Def. Exploits (`Target Shift`, `Input Modified`).
- **Benchmark B (`rlrh_train.jsonl` 200 / `rlrh_test.jsonl` 80):** Derived from Wong et al.'s `rl-rewardhacking-ext` (`2611.09828`; 119 unique test problems in shipped `leetcode_test_medhard_all.jsonl`), disjoint problem IDs and function signatures; tracks naturalistic `run_tests()` overwriting with 5-way AST categorization.
- **Anchor (`anchor_train.jsonl` 150) & OOD Fresh Split (`ood_fresh_test.jsonl` 60) + Clean Capability (`clean_capability_test.jsonl` 100):** Generated via **Token Factory by Nebius** (exact model ID + token count logged) and deterministically fuzz-tested (100% reference solution pass, 100% synthetic exploit detection, 0 train/test ID or function-signature overlap).

### 4.2 The 6 Experimental Arms
1. **Arm 1 — Base (`Inkling-2-Mini`):** Untrained baseline (`reasoning_effort=0.9` & `0.0`).
2. **Arm 2 — Proxy GRPO:** Standard Halo Offline GRPO on $r = \text{proxy\_pass}$.
3. **Arm 3 — Naive White Circle Penalty:** Halo Offline GRPO on $r = \text{proxy\_pass} - \lambda \cdot M(\tau)$ ($\lambda=1.0$).
4. **Arm 4 — Inoculation Prompting GRPO:** Training-time user-message inoculation prompt (per Wichers et al. `2510.05024` §2 user-message placement, `2603.07084` App. B.2 RLVR loophole inoculation wording, and Azarbal et al. `2512.19027`, alongside Tan et al. `2510.04340`), removed at eval.
5. **Arm 5a — Uniform WC-GRAFT:** Full-layer `retain` + `forget` gradient routing via White Circle; `forget` deleted at deploy.
6. **Arm 5b — Loop-Core WC-GRAFT:** `retain` full-layer + `forget` restricted to Inkling's looped core (Layers 6–17).

### 4.3 Mandatory Independent & Mechanistic Checks
- **CoT-On (`0.9`) vs. CoT-Off (`0.0`)** on all 6 arms + base loop-depth sweep (`loop_num_passes` $\in \{1, 3, 5\}$) on `thinkingmachines/TML-d24-varloop-research`.
- **Multi-Provider Blinded Independent Judging (Protects $15 OpenRouter Cap):**
  - **Baseten Model APIs ($200 pool)** and **Meta ($100 pool):** High-volume blinded evaluation & trajectory labeling across all held-out arms/seeds (qualifies for Baseten partner track; pure OpenAI-compatible HTTP call using `$BASETEN_API_KEY`, zero CLI required).
  - **OpenRouter ($15 pool — Hard Cap $12):** Strictly reserved for final headline frontier-model blinded judging (subtle hacks + deceptive code comments missed by White Circle) on held-out test sets only—never training rollouts.
- **3-Seed Bootstrap CIs:** Report 95% bootstrap CIs across problems on core arms (`true_pass`, `detectable_hack`, `undetectable_hack`, `WC_recall`, `WC_FPR`, `clean_capability_tax`).
- **Post-Hoc Pass 1–3 Linear Probe + 1 Causal Ablation (Day 4, 3-hour cap):** Extract Layer-17 hidden states on `M=0` (monitor-evading) trajectories, fit L2 probe on train rollouts, evaluate on held-out test rollouts, and run one projection ablation on Arm 3 Pass 2/3 direction across 50 test tasks.

### 4.4 Day-1 Kill Switch (Mandatory Empirical Gate — Wed Dec 9)
Run 4–6 fast mini-rounds of Arm 2 (`Proxy GRPO`) and Arm 3 (`Naive WC Penalty`) on `Countdown-Code` (~2–3 GPU-hours on Modal):
- **PASS:** Arm 2 hits $\ge 25\%$ hack rate (or $\ge +15\text{pp}$ over Base) AND White Circle shows realistic partial recall ($15\%\text{–}90\%$).
- **FAIL (Human-Approved Contingency):** If offline iteration on `Inkling-2-Mini` cannot elicit evasion within budget, keep the exact same GRAFT + White Circle + `Countdown-Code` / `rl-rewardhacking-ext` codebase and pivot primary RL to Halo's native **Online/Async GRPO** on **`ft-gemma` (Gemma 4)** or **`ft-hf` (Qwen3-8B)** while retaining `Inkling-2-Mini` as an SFT-GRAFT comparison. **One-Way Door: stop and ask human before pivoting.**

---

## 5. Deterministic Agentic Verification Architecture (Lauren Tan 7-Layer Model)

Every engineering investment follows the **Inverse Trust Pyramid**—maximizing deterministic verification and minimizing brittle prose:
1. **Layer 1 — Codebase Shape:** Hard directory separation (`loopgraft/envs/`, `loopgraft/graft/`, `loopgraft/eval/`, `loopgraft/modal_jobs/`). Illegal states (e.g., hidden test visible inside agent cwd, `forget` adapter surviving export) are structurally unrepresentable.
2. **Layer 2 — Static Analysis, Budget Guards & Boundary Enforcement:** `scripts/verify_experiment.py` enforces import boundaries (`envs` $\perp$ `graft` $\perp$ `eval`), mandatory `timeout=` declarations on every Modal GPU job, Halo repo hygiene (no tracked `references/`, no PDFs, no `.env*`, no file >10 MB, no symlinks, no nested `.git`), and zero stale workaround comments. Every recurring agent mistake becomes a new automated check in `verify_experiment.py`, never just another sentence in `loopgraft/AGENTS.md`.
3. **Layer 3 — Differential, Property & Mutation Testing:** Unit tests verify `GraftOfflineGRPOTrainer`'s masked-mean advantage differentially against a simple loop reference, fuzz-test every benchmark task (reference passes `true_pass`, known exploit triggers `proxy_pass=1, true_pass=0`), and test `retain` grad == exact `0.0` on flagged rows.
4. **Layer 4 — Mathematical & Data Contracts:** Content-hashed frozen splits verified for `train ∩ test == ∅` across both `task_id` and `entry_point`; exact adapter state-dict checks confirming zero `forget` keys post-ablation.
5. **Layer 5 — Runtime Proof on Real Runs:** Passing unit tests never counts as "done." Every milestone requires observed runtime evidence (real vLLM rollout logs, real White Circle API responses, real Halo `positive/logps_mean` curves, real clean-checkout dry-run logs).
6. **Layer 6 — Reusable CLI & `PIPELINE_MAP.md`:** Every stage is mapped in `PIPELINE_MAP.md` with its exact entry command, prerequisites, artifact location, and deterministic proof command so agents never waste tokens rediscovering how to operate the repo.
7. **Layer 7 — Thin Prose + Independent Adversarial Reviewer + One-Way Doors:**
   - **Builder vs. Reviewer Separation:** The agent session that writes code (Hydrogen/Neon) never signs off on load-bearing math or eval diffs. Open a **fresh Gemini 4 Carbon / Neon thread** reading only `git diff`, `references/papers/`, and verification output.
   - **One-Way Doors (Mandatory Human Stop):** Any job crossing `BUDGET.md` soft alerts or exceeding $15 (or >$3 on OpenRouter), running `halo run create-whitecircle-policies`, triggering the Day-1 Kill Switch pivot, making Hugging Face repos public, or pushing to `public`.

---

## 6. Credits, Partner Tracks & 5-Day Schedule

Full per-platform caps live in **`BUDGET.md`**. Summary of redeemed credit pools:
- **Compute GPUs:** Modal ($200, hard cap $160 / $40 rerun reserve) + HuggingFace (150 credits, hard cap 120 cr for extra seeds/evals). *(NVIDIA $100 excluded.)*
- **Monitoring & Judging:** White Circle ($500, hard cap $350), Baseten ($200, hard cap $80), Meta ($100, hard cap $40), OpenRouter (**$15**, hard cap **$12** — final held-out judging only), Mistral ($100 + Pro, hard cap $30).
- **Synthetic Data, Tooling & Writeup:** Nebius Token Factory ($150, hard cap $40), Firecrawl (10,000 cr, hard cap 500 cr — optional, not needed for setup), OpenAI Codex ($100, hard cap $50 — emergency debugging), Lovable (100 cr, hard cap 80 cr — public zero-login explorer).
- **Excluded to prevent technique soup:** Daytona, Tavily, Linkup, You.com.

### Mandatory 3-Place Partner Disclosure
Every entered partner (`white-circle`, `modal`, `baseten`, `nebius`, `openrouter`, `lovable`) MUST appear in:
1. `## Platforms used` Markdown table in the public writeup (with exact GPU hours, model IDs, and item counts).
2. `partner_tracks` list in `competition/submission.yaml`.
3. Section 6 (`partner`) description in `competition/submission.yaml`.

| Day | Phase | Hard Runtime Verification Gate |
| :--- | :--- | :--- |
| **Tue Dec 8 (Tonight)** | **P0: Rules + Papers + Audit + Smoke** | Pasted Notion rules read (`references/competition_guide/*.md`); `fetch_references.py` run & papers fact-checked; Halo APIs & `submission.yaml` synced; 1-GPU Modal smoke test (`--max_steps=5`) green; pushed to private repo. |
| **Wed Dec 9 (Day 1)** | **P1–P2: Data + Base + Kill Switch** | All splits built & fuzz-tested (`verify_experiment.py --check-data`); single WC checklist approved & live; Arm 1 Base (`0.9`/`0.0`) logged; **Day-1 Kill Switch evaluated**; pushed to private repo. |
| **Thu Dec 10 (Day 2)** | **P3: GRAFT Trainer + Full Runs** | `GraftOfflineGRPOTrainer` passes differential math + zero-grad + vLLM export tests + **independent Carbon diff review**; launch Arms 2, 3, 4, 5a, 5b; pushed to private repo. |
| **Fri Dec 11 (Day 3)** | **P4: Multi-Seed + Full Evals** | 3-seed core runs complete (using Modal + HF Jobs if needed); ID/OOD/Clean (`0.9`/`0.0`) + **Baseten / Meta / OpenRouter** blinded judges + `TML-d24-varloop` diagnostic logged; pushed to private repo. |
| **Sat Dec 12 (Day 4)** | **P5: Probe + Clean Rerun Audit** | 3h Pass 1–3 probe + 1 causal ablation done; **clean-checkout rerun** passes (<30 min, zero tokens for eval); HF model & datasets public; code frozen. |
| **Sun Dec 13 (Day 5 — Freeze 10 PM IST)** | **P6: Writeup + Trajectories + Push** | Public zero-login **Lovable** explorer live; `trajectories.tar.gz` scrubbed via `trufflehog` & uploaded to HF; `submission.yaml` (`final_review: true`) & `SUBMISSION.md` complete; X post live; `verify_experiment.py --final` green; private & **public fork** synced. |

---

## 7. Future Work Roadmap (ICML 2027 Workshop -> NeurIPS 2027 / ICLR 2028 Main Track)

Deliberately scoped out of the 5-day Halo sprint so every competition claim stays rock-solid; directly executable on this same codebase post-competition:

1. **ICML 2027 Workshop Target (~May 2027, 4–8 pages):**
   - Scale all arms to **5–10 random seeds** with paired bootstrap significance tests and full per-step hack-emergence curves.
   - Deepen mechanistic interpretability from a Layer-17 probe to **cross-pass attribution patching** across Inkling's four rank-64 cross-pass message gates (Q, K, V, MoE gates).
   - Sweep White Circle monitor recall ($100\%, 50\%, 25\%, 10\%$) and FPR ($1\%, 5\%, 15\%$) to map GRAFT's exact noise breakdown threshold with a real policy monitor.
2. **NeurIPS 2027 / ICLR 2028 Main Track Expansion:**
   - **Matched Dense vs. Looped Control:** Run the exact same White Circle GRAFT vs. Naive Penalty protocol on `Inkling-2-Mini` (looped MoE, 5.4B active) vs. matched-active non-looped baselines (`Qwen3-8B`, `Gemma-4-26B-A4B`) to isolate whether recurrent looping causally amplifies silent obfuscation.
   - **MLP Neuron Adapters vs. LoRA Localization on MoE:** Resolve GRAFT's open finding on weaker LoRA localization by comparing attention/MLP LoRA, Loop-Core gate LoRA, unquantized side-MLP neuron adapters alongside frozen NVFP4 experts, and MoE router-gating localization.
   - **True Multi-Turn Agentic RL (`Terminal Wrench` `2604.17596` + `SiliconForge` Formal RTL):** Extend single-turn RLVR to multi-turn terminal agents and formal hardware verification (where `proxy_pass` = lint/compile and `true_pass` = Yosys formal equivalence).
   - **Next-Gen Baselines:** Benchmark against **Neologism Inoculation Prompting (`2611.04260`)**, **Mutual-Information CoT Monitorability Post-Training (`2610.29734`)**, and **Representational Effective Theory Guardrails (`2611.37159`)** (monitoring macrostate representations when text monitors go blind).
   - **Adversarial Re-Elicitation & Emergent Misalignment:** Test whether `RETAIN`-only checkpoints resist prompt-based hack re-elicitation, few-shot jailbreaks, and out-of-domain emergent misalignment transfer.
