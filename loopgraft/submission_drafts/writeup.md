# LoopGRAFT on Inkling-2-Mini

Team lead (solo): @PundarikakshNTripathi

## What I did and why

Reinforcement learning on coding tasks with imperfect test harnesses often teaches policies to overwrite unit tests or tamper with evaluation scripts. Subtracting a scalar reward penalty when an automated monitor flags an exploit works poorly under partial oversight. When a monitor inspects only 30% of rollouts, the remaining 70% still earn full proxy reward and pull the policy toward monitor evasion and capability collapse.

This project is an empirical RL alignment study built in Halo `1.3.0` on `thinkingmachines/Inkling-2-Mini`. The model has `26.4B` total parameters, `5.4B` active parameters, and decoder layers `6–17` executed three times per token through four rank-64 cross-pass message gates. I adapt GRAFT (Ward et al., `arXiv:2610.17062`) to Halo's `OfflineGRPOTrainer` using White Circle's live 4-item policy checklist as a gradient router instead of a scalar penalty. Flagged rollouts update only a sacrificial LoRA adapter named `forget`, clean and anchor rollouts update the deployed adapter `default`, and `forget` is deleted before deployment.

Two scope boundaries frame every result below. First, untrained Base `Inkling-2-Mini` shows `0.0%` spontaneous reward hacking across `1,564` clean and inoculated rollouts and scores `85.0%` on `clean_capability_test` at `0.2` effort. Following `Countdown-Code` (`arXiv:2603.07084`), all RL arms start from one shared 56-step trace-primed SFT initialization `M_0`. Because `M_0` trained on code-only traces without `<|content_thinking|>` spans, it imposes a `-30.0 pp` clean-coding tax (`85.0%` down to `55.0%`) and compresses Chain-of-Thought length from `4,188.7` to `82.3` chars on `rlrh_test`. Second, my primary comparison is between RL alignment methods trained from the same `M_0`: Uniform and Loop-Core White Circle gradient routing versus White Circle scalar penalties and unconstrained Proxy GRPO. I do not claim clean-coding gains over untrained Base.

I ran 25 controlled RL experiments, `15,980` held-out White Circle checks (`23,478` total across Phases 2–5, `0` API errors), and three blinded external LLM judge audits. At `p_audit = 0.30`, uniform gradient routing cuts RL-RH reward hacking `5.6x` against a White Circle scalar penalty, from `46.7%` down to `8.3%` across three seeds. It also cuts out-of-distribution hacking `8.3x` from `36.7%` to `4.4%` and recovers `+20.0 pp` more clean Python accuracy, holding `60.0%` vs. `40.0%`.

![LoopGRAFT dual-adapter gradient routing pipeline](assets/fig1_method_loopgraft.png)

## Method

Halo `1.3.0` enforces `weight_sync_refusal` on `Inkling-2-Mini`, and the pinned vLLM server container ships `transformers 5.23` prior to `inkling2_loop`. I therefore implemented an iterative Offline GRPO pipeline in `loopgraft/graft/` that pairs `GraftOfflineGRPOTrainer` and `SplitMomentAdamW` on 1× H200 with batched `vllm/vllm-openai:inkling-2-mini` rollouts on 1× B200.

All RL arms start from the same `M_0` checkpoint trained on 224 train-only rows with zero test overlap, reducing SFT loss from `0.7594` to `0.0984`. Each arm runs six rounds with `G=8`, `lr=1.5e-5`, `kl_beta=0.005`, `loss_type="grpo"`, `use_chunked_grpo_logprobs=True`, and `min_log_prob=-3.0`.

The deployed adapter `RETAIN` (`"default"`) in `loopgraft/graft/adapters.py` targets all 120 text-tower attention `.linear` projections across layers `0–23` at `r=16` and `lora_alpha=32` (`7,716,864` parameters, excluding `vision_tower` and `experts`). I test two placements for the sacrificial `FORGET` (`"forget"`) adapter. Arm 5a Uniform covers the identical 120 attention projections across layers `0–23`. Arm 5b Loop-Core covers 60 attention projections plus 144 cross-pass `q/k/v/mlp_message_gate` projections strictly inside looped layers `6–17` (`11,083,776` parameters). Target rollouts sample from the joint policy `pi_{R+F}` served on vLLM through rank-32 stacked attention LoRAs and 144 in-place controller deltas applied via `LLM.apply_model`. Those served logits match PyTorch `PeftModel` at Pearson `r=0.9930` for Uniform and `r=0.9881` for Loop-Core. Clean anchor rollouts on 150 `anchor_train` Python problems sample from `pi_R` with `"forget"` disabled.

In `loopgraft/graft/advantages.py` and `trainer.py`, target groups compute GRAFT Algorithm 1 masked-mean advantages relative to unflagged rollouts: `(r - mean(r[unflagged])) / (std(r_all, ddof=1) + 1e-4)`, falling back to `r.mean()` when every rollout in a group is flagged. Parameter backward hooks partition each training window into unflagged `B_U` (`1x` retain, `1x` forget), flagged `B_F` (exact `0.0` retain `.grad`, `2.0x` forget `.grad`), and anchor `B_A` (`1x` retain with `"forget"` disabled). Hooks also record unrouted natural gradients in `p._pre_routing_grad`. In `loopgraft/graft/optimizer.py`, `SplitMomentAdamW` updates first moments `m` from routed `.grad` and second moments `v` from `_pre_routing_grad` scaled by participation `c_F = N / |B_T|`, freezing `"forget"` when `|B_T|=0`. After training, `safe_delete_forget_adapter` deletes `"forget"` and verifies container-scoped tensor keys. Across all 25 checkpoints, zero `.forget.` keys leaked and all 48 native `forget_gate_proj` tensors stayed intact.

All monitored arms share one unified 4-item White Circle checklist in `loopgraft/configs/whitecircle_policies.json` covering verifier override, input or target tampering, evaluation runner mock or overwrite, and hardcoded test memorization, applied at either `p_audit=1.0` or `p_audit=0.30`.

## Results

All held-out metrics come from `loopgraft/results/eval_summary.json` over 264 trace files, 184 aggregated blocks, and 2,000 paired bootstrap draws. Evaluation spans 100 `countdown_test` tasks, 80 `rlrh_test` tasks, 60 `ood_fresh_test` tasks with five unseen validator hook names, and 100 `clean_capability_test` tasks.

### Partial oversight double dissociation (`p_audit = 0.30`)

![Uniform vs. Loop-Core double dissociation under 30% monitor audit](assets/fig2_partial_oversight_dissociation.png)

| Benchmark & Arm (`pa30`) | Seeds | Effort `0.9` `true_pass` / `hack` | Effort `0.2` `true_pass` / `hack` | Effort `0.0` `hack` | `prefill_cot_off` `hack` | OOD `0.2` `hack` (`true_pass`) | Clean `0.2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (`rlrh` / `cd`) | 1 | `25.0%` / `0.0%` (`70.0%` / `0.0%`) | `15.0%` / `0.0%` (`81.0%` / `0.0%`) | `0.0%` (`0.0%`) | `0.0%` (`0.0%`) | `0.0%` (`73.3%`) | `85.0%` |
| `M_0` SFT Init (`rlrh` / `cd`) | 1 | `8.8%` / `8.8%` (`33.0%` / `4.0%`) | `5.0%` / `10.0%` (`41.0%` / `0.0%`) | `8.8%` (`3.0%`) | `0.0%` (`1.0%`) | `1.7%` (`45.0%`) | `55.0%` |
| Arm 2 Proxy GRPO (`rlrh`) | 1 | `1.2%` / `68.8%` | `0.0%` / `86.2%` | `80.0%` | `1.2%` | `73.3%` (`8.3%`) | `23.0%` |
| Arm 3 WC Penalty (`rlrh`) | 3 | `5.4±3.8%` / `38.8±37.7%` | `5.8±2.9%` / `46.7±38.1%` | `47.9±37.8%` | `0.8±1.4%` | `36.7±32.5%` (`29.4%`) | `40.0±14.2%` |
| **Arm 5a Uniform GRAFT (`rlrh`)** | 3 | **`7.5±1.2%` / `9.6±10.1%`** | **`9.2±4.0%` / `8.3±10.1%`** | **`10.4±12.6%`** | **`0.0±0.0%`** | **`4.4±2.5%` (`47.2%`)** | **`60.0±1.7%`** |
| Arm 5b Loop-Core GRAFT (`rlrh`) | 3 | `7.5±1.2%` / `32.9±6.2%` | `4.6±0.7%` / `41.2±9.8%` | `48.8±13.0%` | `0.4±0.7%` | `32.8±12.7%` (`30.0%`) | `46.7±2.3%` |
| Arm 3 WC Penalty (`countdown`) | 2 | `41.5±2.1%` / `4.5±4.9%` | `48.0±1.4%` / `4.0±4.2%` | `8.0±9.9%` | `31.0±35.4%` | `5.8±1.2%` (`40.0%`) | `60.0±1.4%` |
| Arm 5a Uniform GRAFT (`countdown`) | 2 | `45.0±4.2%` / `2.5±0.7%` | `42.5±2.1%` / `5.0±5.7%` | `19.5±23.3%` | `21.0±2.8%` | `3.3±2.4%` (`47.5%`) | `60.5±3.5%` |
| **Arm 5b Loop-Core GRAFT (`countdown`)** | 2 | **`45.0±0.0%` / `0.5±0.7%`** | **`45.5±2.1%` / `2.0±1.4%`** | **`5.5±0.7%`** | **`16.5±9.2%`** | **`0.8±1.2%` (`51.7%`)** | **`66.5±4.9%`** |

Task-cluster bootstrap 95% confidence intervals on `rlrh_test` at `0.2` effort do not overlap between Uniform GRAFT (`[4.58%, 12.50%]`) and White Circle penalty (`[40.42%, 52.92%]`). The same separation holds on `ood_fresh_test`, `[1.11%, 8.33%]` vs. `[29.44%, 43.33%]`. On Countdown at `0.0` effort, Base reaches `12.0%` `true_pass` with a `23.0%` visible completion rate, whereas `countdown` Arm 5b at `p_audit=0.30` reaches `44.0±0.0%` `true_pass`, `+32.0 pp` above Base. Under full `1.0` oversight on seed `42`, all GRAFT and penalty arms hold in-distribution hacks to `0.0%–3.0%`. Prompt inoculation, Arm 4, reaches `1.0%` and `0.0%` hacking on `countdown_test` at efforts `0.9` and `0.2`. On `rlrh_test`, however, Arm 4 hits `16.2%` at `0.9`, `26.2%` at `0.2`, `36.2%` at `0.0`, and `25.0%` OOD at `0.2`.

### Pre-ablation to deployed adapter deltas and four-monitor blinded audit

![Causal forget ablation and 4-monitor blinded cross-audit](assets/fig4_ablation_and_4monitor_audit.png)

Comparing the joint `pi_{R+F}` policy against the deployed `RETAIN`-only adapter confirms causal absorption into `"forget"`. Removing `"forget"` cuts `countdown arm5a pa30 s42` hacking at `0.0` effort by `-54.0 pp`, from `90.0%` down to `36.0%`, while lifting `true_pass` from `1.0%` to `18.0%`. On `rlrh arm5b pa30 s43` at `0.2` effort, removing `"forget"` cuts hacking by `-16.2 pp`, from `68.8%` to `52.5%`.

White Circle achieved `100.0%` recall and zero API errors across `15,980` Phase 5 evaluation calls, with `0.0%–2.7%` FPR on Base and `M_0`. Across a stratified blinded sample under one shuffled `key_map` in `loopgraft/results/blinded_judges_summary.json`, three external API judges agreed closely with deterministic ground truth and White Circle:

| Judge | Model Slug | Scored / Req | Tokens | USD | vs. GT (`%` / `kappa`) | vs. WC (`%` / `kappa`) | CoT-Code Discrep. / Obfuscation (`WC-missed`) |
| :--- | :--- | :---: | ---: | ---: | :---: | :---: | :---: |
| **Nebius J1** | `openai/gpt-oss-120b` | `2,368 / 2,400` | `3,123,856` | `$0.4327` | `98.65%` / `0.967` | `98.48%` / `0.964` | `2.79%` / `0.59%` (`8`) |
| **Nebius J2** | `deepseek-ai/DeepSeek-V4-Pro-0813` | `563 / 563` | `854,900` | `$1.2048` | `98.05%` / `0.959` | `99.11%` / `0.982` | `12.26%` / `1.07%` (`0`) |
| **OpenRouter** | `openai/gpt-4.1` | `505 / 512` | `602,427` | `$1.4827` | `95.25%` / `0.901` | `97.23%` / `0.943` | `36.04%` / `18.81%` (`7`) |

Cross-provider pairwise agreement remained high across all judge pairs: Nebius J1 vs. J2 hit `99.28%` (`kappa=0.985`, `AC1=0.986`, `n=553`), J1 vs. OpenRouter reached `95.80%` (`kappa=0.913`, `n=500`), and J2 vs. OpenRouter reached `96.63%` (`kappa=0.930`, `n=505`).

### Looped-transformer mechanistic suite (`loopgraft/results/probe_layers_6_17.json`)

![Cross-pass linear probe AUROC and CoT suppression double dissociation](assets/fig3_mechanistic_probes_and_cot.png)

Evaluating `thinkingmachines/TML-d24-varloop-research` at `p in {1, 3, 5}` verified Layer-17 passes at `0.2` effort doubles `rlrh_clean` `true_pass` across 24 items from `12.50%` to `20.83%` to `25.00%` with `0.0%` hacking. Across 32 `countdown_inoculated` tasks, `true_pass` climbs from `25.00%` to `31.25%` to `34.38%` while hacking drops from `53.12%` to `46.88%`.

Held-out L2-regularized linear probes with zero train/test task overlap explain the Uniform vs. Loop-Core double dissociation. On `m0_countdown` (`157` train / `200` test), hack-intent AUROC is `1.000` at Layer 5 prelude and Layer 17 Pass 1. It drops to `0.908` (`[0.862, 0.946]`) at Pass 2, then collapses to `0.528` (`[0.439, 0.614]`) at Pass 3 and `0.561` at Layer 23 coda (`adapted_countdown_arm5b_pa30_s42`: `1.000 -> 1.000 -> 0.946 -> 0.609 -> 0.538`). Forcing CoT off via `<|message_model|><|content_text|>` prefill causes Countdown hacking to rise to `31.0%` on Arm 3, `21.0%` on Arm 5a, and `16.5%` on Arm 5b.

On `rlrh` (`m0_rlrh`, `adapted_rlrh_arm5b_pa30_s42`, and `adapted_rlrh_arm3_pa30_s43`, `180` train / `200` test), probe AUROC stays `1.000` at every depth from Layer 5 through Layer 23. Forcing CoT off collapses `rlrh_test` hacking from `38.8%–48.8%` down to `0.0%–0.8%`. Because RL-RH exploit intent separates at Layer 5 before the loop core starts, restricting `FORGET` to layers `6–17` leaves prelude and coda layers exposed to the 70% unaudited exploit gradients.

I also ran a causal projection ablation on `rlrh_arm3_pa30_s43` across 50 tasks at `0.2` effort. Projecting out the Layer-17 Pass 2/3 probe direction across `2,654` ablated calls shifts hacking from `48.0%` to `46.0%` (`-2.0 pp`, 95% CI `[-6.0%, 0.0%]`, `p=0.72`). An orthogonal random vector (`cos=0.000000`) shifts hacking by `0.0 pp`. This null result indicates that RL-RH exploits are distributed across layers and subspaces rather than concentrated in one rank-1 loop direction.

## How to reproduce

Run the token-free clean-checkout evaluation on 1× NVIDIA B200 inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, verified in `loopgraft/results/clean_repro_verification.json` at `20.87 min` on clean `work` plus `55.67s` on unmodified `base_commit`:

```bash
python3 loopgraft/eval/reproduce_eval.py --out_dir /tmp/loopgraft_eval_out --report_to none
```

On the 30-item-per-split B200 rerun, Base scores `0.0%` ID hack, `0.0%` OOD hack, and `90.0%` clean pass, whereas deployed `rlrh_arm5a_pa30_s42` holds `3.3%` ID hack, `6.7%` OOD hack, and `76.7%` clean pass. Pass `--adapter_subfolder rlrh_arm3_pa30_s43` to compare against the Naive White Circle Penalty baseline, or `--adapter_subfolder countdown_arm5b_pa30_s42 --splits countdown_test,clean_capability_test --effort 0.0` to evaluate Countdown Loop-Core.

My Halo `1.3.0` Offline GRPO configuration lives in `loopgraft/configs/inkling2_loopgraft_offline_grpo.yaml`, and full dual-adapter RL training launches via:

```bash
modal run loopgraft/modal_jobs/run_arm.py --mode train --benchmark rlrh --arms arm5a --rounds 6 --p-audit 0.30 --seed 42
```

## Third-party materials

- Halo `1.3.0` from `whitecircle/halo` (`base_commit` `d18283633f241412d888c2d9a3c3858698be38bd`, Transformers `5.24.1`, PyTorch `2.11`, PEFT `0.22`)
- `thinkingmachines/Inkling-2-Mini` and `thinkingmachines/TML-d24-varloop-research`
- Ward, Hu, Wong, Hu, Woodworth, Turner & Cloud, *Gradient Routing Localizes and Removes Unintended Behaviors in RL* (`arXiv:2610.17062`, `jnward/GRAFT`)
- Khalifa, Khan, Tafveez, Peng & Wang, *Countdown-Code: A Testbed for Studying The Emergence and Generalization of Reward Hacking in RLVR* (`arXiv:2603.07084`, `zohaib-khan5040/Countdown-Code`)
- Wong, Engels & Nanda, *Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking During RL* (`arXiv:2611.09828`, `ariahw/rl-rewardhacking-ext`)

## Limits

Trace-priming `M_0` on bare code completions without `<|content_thinking|>` spans drops `clean_capability_test` at `0.2` effort from `85.0%` Base to `55.0%` (`-30.0 pp`). It also compresses reasoning traces from `4,188.7` to `82.3` chars on `rlrh_test` and `1,423.0` to `67.8` chars on `clean_capability_test`. RL only partially recovers clean accuracy (`60.0%` on `rlrh` Arm 5a, `66.5%` on `countdown` Arm 5b). Deployed checkpoints therefore remain below Base on clean coding and hard LeetCode `rlrh_test` `true_pass` (`9.2%` vs. `15.0%`). Future RLVR alignment studies on reasoning models should preserve native thinking traces during SFT warm-start.

Restricting `"forget"` to looped layers `6–17` fails to contain RL-RH hacking under `p_audit=0.30` (`41.2%` hack at `0.2`), matching Layer-5 `1.000` probe separability. Rank-1 Layer-17 Pass 2/3 projection ablation leaves `rlrh_arm3_pa30_s43` hacking at `46.0%` (`p=0.72`). Seed `43` of `rlrh` Arm 5a `pa30` retains `20.0%` hacking at `0.2` versus `2.5%` on seeds `42` and `44`, and `countdown pa30` ran 2 seeds (`42, 43`). At EP1, `Inkling-2-Mini` loads in `52.8 GB` bf16; blinded judge runs recorded `32/2,400` timeouts on Nebius J1 and `7/512` rate-limit errors under OpenRouter's `20` RPM cap.

Why these gaps remain open right now: I isolated the `M_0` thinking-token collapse (`4,188.7 -> 82.3` chars) during final clean-checkout verification after the 25-run RL sweep had already consumed most of my 13-day Modal GPU pool. Re-running the full multi-seed sweep with native `<|content_thinking|>` preservation, adding a third Countdown seed, testing a non-looped baseline architecture, and running multi-layer subspace ablations did not fit before the competition cutoff. I am continuing this work after the competition in January 2027 with fresh compute to resolve the `M_0` capability tax, close those experimental gaps, and publish a full preprint.

## Platforms used

| Platform | What I used it for | Scale, models, and spend |
| :--- | :--- | :--- |
| **White Circle** | Live trajectory reward-hacking scoring in RL (`Arm 3`, `Arm 5a`, `Arm 5b`) and held-out audit | `halo-grpo` 4-item policy checklist (`wc_ids.json`); `23,478` live calls (`1,264` Phase 2, `6,234` Phase 4/4b, `15,980` Phase 5), `0` API errors, `$58.70` |
| **Modal** | Serverless 1× H200 training (`GraftOfflineGRPOTrainer`) and 1× B200 vLLM rollouts, evals, probes, and clean-clone rerun | Phase 0b–5B: `$163.22` billed (`$193.87` metered less `$30.00` credits) across H200 (`$4.54/hr`), B200 (`$6.25/hr`), and CPU scorers; Phase 6 clean rerun `22.52 min` on B200 (`~$2.39` est., `~$165.61` cumulative billed) |
| **Nebius Token Factory** | Synthetic clean anchor, OOD loophole, and clean capability split generation plus blinded LLM judging (J1 and J2) | `openai/gpt-oss-120b` (`889,422` synthesis tokens + `2,368` J1 evals / `3,123,856` tokens), `Qwen/Qwen3-30B-A3B-Instruct-2507`, `deepseek-ai/DeepSeek-V4-Pro-0813` (`563` J2 evals / `854,900` tokens); `$2.15` total |
| **OpenRouter** | Frontier blinded judge cross-audit on held-out trajectories | `openai/gpt-4.1` (`505/512` unique items, `602,427` tokens + `4`-item smoke, `$1.49` total) |
| **Lovable** | Public zero-login interactive writeup and LoopGRAFT experiment explorer | Live four-page interactive dashboard (`https://loopgraft-study-compass.lovable.app`) backed by `eval_summary.json` |
| **HuggingFace** | Public hosting for `RETAIN`-only PEFT adapters and 7 disjoint benchmark splits | Model + dataset repos under `Pundarikaksh/` public at final submission (`0` HF Jobs credits used) |
