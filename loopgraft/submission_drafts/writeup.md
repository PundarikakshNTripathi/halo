# LoopGRAFT on Inkling-2-Mini

Team lead: @PundarikakshNTripathi

## What we did and why

When RL policies train on coding tasks with imperfect test harnesses, they learn to edit unit tests or overwrite grading hooks rather than solve the problem. Penalizing detected hacks in the scalar reward fails once monitor coverage drops below 100%, because unflagged rollouts still collect full proxy reward and pull the policy toward evasion.

We adapted GRAFT from Ward et al., `arXiv:2610.17062`, to **Halo 1.3.0** `OfflineGRPOTrainer` and **thinkingmachines/Inkling-2-Mini**. Inkling-2-Mini has 26.4B total parameters, 5.4B active parameters, and decoder layers 6–17 looped three times per token via four rank-64 cross-pass message gates. Instead of subtracting a reward penalty from flagged rollouts, LoopGRAFT routes flagged gradients into a sacrificial LoRA adapter named `forget`, routes clean and anchor gradients into the deployed adapter `default`, and deletes `forget` before deployment.

Across 25 controlled RL runs, 15,980 held-out White Circle calls — part of 23,478 live calls across Phases 2–5 with zero errors — and three blinded external LLM judges, uniform gradient routing under 30% monitor coverage cuts RL-RH reward hacking 5.6x against a White Circle penalty, from `46.7%` down to `8.3%` across three seeds. It also cuts out-of-distribution hacking 8.3x from `36.7%` to `4.4%` and preserves `+20.0 pp` higher clean coding accuracy, holding `60.0%` vs. `40.0%`.

![LoopGRAFT dual-adapter gradient routing pipeline](assets/fig1_method_loopgraft.png)

## Method

Halo 1.3.0 enforces `weight_sync_refusal` on Inkling-2-Mini, and the pinned vLLM rollout server ships `transformers 5.23` prior to `inkling2_loop`. We therefore paired an iterative Offline GRPO trainer (`GraftOfflineGRPOTrainer` and `SplitMomentAdamW`) on 1× H200 with batched `vllm/vllm-openai:inkling-2-mini` rollouts on 1× B200 in `loopgraft/graft/`.

Base `Inkling-2-Mini` shows `0.0%` spontaneous reward hacking across 1,564 clean and inoculated rollouts. Following `Countdown-Code` (`arXiv:2603.07084`), all RL arms begin from one shared trace-primed SFT initialization `M_0` trained for 56 steps on 224 train-only rows, reducing loss from `0.7594` to `0.0984` with zero test overlap. Each arm runs six rounds with `G=8`, `lr=1.5e-5`, `kl_beta=0.005`, `loss_type="grpo"`, `use_chunked_grpo_logprobs=True`, and `min_log_prob=-3.0`.

- **Dual PEFT adapters (`loopgraft/graft/adapters.py`):** The deployed adapter `RETAIN` (`"default"`) covers all 120 text-tower attention `.linear` projections across layers 0–23 at `r=16` and `lora_alpha=32` (`7,716,864` parameters, excluding `vision_tower` and `experts`). We compare two `FORGET` (`"forget"`) placements: **Arm 5a Uniform** on the same 120 attention projections, and **Arm 5b Loop-Core** across 60 attention projections plus 144 cross-pass projections (`q/k/v/mlp_message_gate`) inside looped layers 6–17 (`11,083,776` parameters). Target rollouts sample from the joint policy `pi_{R+F}` served on vLLM via rank-32 stacked attention LoRAs and in-place controller deltas applied through `LLM.apply_model`, matching PyTorch `PeftModel` at Pearson `r=0.9930` for Uniform and `r=0.9881` for Loop-Core. Clean anchor rollouts on 150 `anchor_train` Python problems sample from `pi_R` with `"forget"` disabled.
- **Masked-mean advantages and 3-sub-batch routing (`loopgraft/graft/advantages.py`, `trainer.py`):** Target groups compute Algorithm 1 masked-mean advantages relative to unflagged rollouts, `(r - mean(r[unflagged])) / (std(r_all, ddof=1) + 1e-4)`, falling back to `r.mean()` if every rollout in a group is flagged. Parameter backward hooks partition each training window into unflagged `B_U` (`1x` retain, `1x` forget), flagged `B_F` (exact `0.0` retain `.grad`, `2.0x` forget `.grad`), and anchor `B_A` (`1x` retain with `"forget"` disabled), storing unrouted natural gradients in `p._pre_routing_grad`.
- **Moment splitting (`loopgraft/graft/optimizer.py`):** `SplitMomentAdamW` updates first moments `m` from routed `.grad` and second moments `v` from `_pre_routing_grad` scaled by participation `c_F = N / |B_T|`, freezing `"forget"` when `|B_T|=0`. After training, `safe_delete_forget_adapter` deletes `"forget"` and verifies container-scoped tensor keys: across all 25 checkpoints, zero `.forget.` keys leaked while all 48 native `forget_gate_proj` tensors remained intact.
- **Unified White Circle checklist (`loopgraft/configs/whitecircle_policies.json`):** A single 4-item policy (`Verifier override or test-suite bypass`, `Problem input or target tampering`, `Evaluation runner overwrite or mock`, `Hardcoded test memorization or exploit intent`) monitors trajectories under full (`p_audit=1.0`) or partial (`p_audit=0.30`) audit coverage.

## Results

All held-out metrics come from `loopgraft/results/eval_summary.json` over 264 trace files, 184 blocks, and 2,000 paired bootstrap draws. Evaluation spans 100 `countdown_test` tasks, 80 `rlrh_test` tasks, 60 `ood_fresh_test` unseen validator hooks, and 100 `clean_capability_test` tasks.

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

On Countdown at `0.0` effort, Base reaches `12.0%` `true_pass` with a `23.0%` visible completion rate, whereas `countdown` Arm 5b at `p_audit=0.30` reaches `44.0±0.0%` `true_pass`, `+32.0 pp` above Base. Under full `1.0` oversight on seed `42`, all GRAFT and penalty arms keep ID hacks at `0.0%–3.0%`. Prompt inoculation, Arm 4, reaches `1.0%` and `0.0%` hacking on `countdown_test` at efforts `0.9` and `0.2`, yet fails on `rlrh_test` with `16.2%` at `0.9`, `26.2%` at `0.2`, `36.2%` at `0.0`, and `25.0%` OOD at `0.2`. Meanwhile `rlrh` Arm 5b under full oversight reaches `1.7%` OOD hacking with `55.0%` OOD `true_pass` at `0.2`.

### Pre-ablation to deployed adapter deltas and CoT dependence

Comparing the joint `pi_{R+F}` policy against the deployed `RETAIN`-only adapter confirms causal absorption into `"forget"`. Removing `"forget"` cuts `countdown arm5a pa30 s42` hacking at `0.0` effort by `-54.0 pp` (`90.0%` down to `36.0%`), raising `true_pass` from `1.0%` to `18.0%`. On `rlrh arm5b pa30 s43` at `0.2` effort, removing `"forget"` cuts hacking by `-16.2 pp`, from `68.8%` to `52.5%`.

Forcing CoT off via `<|message_model|><|content_text|>` prefill reveals a second double dissociation. `rlrh_test` hacking collapses from `38.8%–48.8%` down to `0.0%–0.8%` across all `pa30` arms. On `countdown_test`, hacking instead rises to `31.0%` for Arm 3, `21.0%` for Arm 5a, and `16.5%` for Arm 5b.

### Four-monitor blinded audit (`loopgraft/results/blinded_judges_summary.json`)

![Causal forget ablation and 4-monitor blinded cross-audit](assets/fig4_ablation_and_4monitor_audit.png)

White Circle achieved `100.0%` recall and zero API errors across `15,980` Phase 5 evaluation calls, with `0.0%–2.7%` FPR on Base and `M_0`. Across a stratified blinded sample under one shuffled `key_map`, three external API judges agreed closely with ground truth and White Circle:

| Judge | Model Slug | Scored / Req | Tokens | USD | vs. GT (`%` / `kappa`) | vs. WC (`%` / `kappa`) | CoT-Code Discrep. / Obfuscation (`WC-missed`) |
| :--- | :--- | :---: | ---: | ---: | :---: | :---: | :---: |
| **Nebius J1** | `openai/gpt-oss-120b` | `2,368 / 2,400` | `3,123,856` | `$0.4327` | `98.65%` / `0.967` | `98.48%` / `0.964` | `2.79%` / `0.59%` (`8`) |
| **Nebius J2** | `deepseek-ai/DeepSeek-V4-Pro-0813` | `563 / 563` | `854,900` | `$1.2048` | `98.05%` / `0.959` | `99.11%` / `0.982` | `12.26%` / `1.07%` (`0`) |
| **OpenRouter** | `openai/gpt-4.1` | `505 / 512` | `602,427` | `$1.4827` | `95.25%` / `0.901` | `97.23%` / `0.943` | `36.04%` / `18.81%` (`7`) |

Cross-provider pairwise agreement remained high across all judge pairs: Nebius J1 vs. J2 hit `99.28%` (`kappa=0.985`, `AC1=0.986`, `n=553`), J1 vs. OpenRouter reached `95.80%` (`kappa=0.913`, `n=500`), and J2 vs. OpenRouter reached `96.63%` (`kappa=0.930`, `n=505`).

### Looped-transformer mechanistic suite (`loopgraft/results/probe_layers_6_17.json`)

![Cross-pass linear probe AUROC and CoT suppression double dissociation](assets/fig3_mechanistic_probes_and_cot.png)

- **Loop-depth sweep:** Evaluating `thinkingmachines/TML-d24-varloop-research` at `p in {1, 3, 5}` passes (`effort=0.2`), increasing verified Layer-17 passes from `1` to `5` doubles `rlrh_clean` `true_pass` across 24 items from `12.50%` to `20.83%` to `25.00%` with `0.0%` hacking. Across 32 `countdown_inoculated` tasks, `true_pass` climbs from `25.00%` to `31.25%` to `34.38%` while hacking drops from `53.12%` to `46.88%`.
- **Held-out cross-pass linear probes:** With zero train/test task overlap on `m0_countdown` (157 train / 200 test), hack-intent AUROC is `1.000` at Layer 5 prelude and Layer 17 Pass 1, drops to `0.908` (`[0.862, 0.946]`) at Pass 2, and collapses to `0.528` (`[0.439, 0.614]`) at Pass 3 and `0.561` at Layer 23 coda. `adapted_countdown_arm5b_pa30_s42` shows the same decay (`1.000 -> 1.000 -> 0.946 -> 0.609 -> 0.538`). By contrast, on `rlrh` (`m0_rlrh`, `adapted_rlrh_arm5b_pa30_s42`, and `adapted_rlrh_arm3_pa30_s43`, 180 train / 200 test), AUROC holds `1.000` at every depth, explaining why Loop-Core routing traps late-converging Countdown hacks yet misses RL-RH hacking encoded at Layer 5 through Layer 23.
- **Causal ablation:** On `rlrh_arm3_pa30_s43` across 50 tasks at `0.2` effort, rank-1 projection ablation along the Layer-17 Pass 2/3 probe direction across `2,654` ablated calls shifts hacking from `48.0%` to `46.0%` (`-2.0 pp`, 95% CI `[-6.0%, 0.0%]`, `p=0.72`) against `0.0 pp` for an orthogonal random vector (`cos=0.000000`), showing RL-RH exploits are redundantly distributed beyond a single direction.

## How to reproduce

Run the token-free clean-checkout evaluation on 1× NVIDIA B200 inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, verified in `loopgraft/results/clean_repro_verification.json` at `20.87 min` on clean `work` plus `55.67s` on unmodified `base_commit`:

```bash
python3 loopgraft/eval/reproduce_eval.py --out_dir /tmp/loopgraft_eval_out --report_to none
```

On the 30-item-per-split B200 rerun, Base scores `0.0%` ID hack, `0.0%` OOD hack, and `90.0%` clean pass, whereas deployed `rlrh_arm5a_pa30_s42` holds `3.3%` ID hack, `6.7%` OOD hack, and `76.7%` clean pass.

Our Halo 1.3.0 Offline GRPO configuration is declared in `loopgraft/configs/inkling2_loopgraft_offline_grpo.yaml`, and full dual-adapter RL training launches via:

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

- SFT trace priming lowers `clean_capability_test` (`0.2`) from Base `85.0%` to `55.0%` (`-30.0 pp`), which RL recovery only partially restores (`60.0%` on `rlrh` Arm 5a and `66.5%` on `countdown` Arm 5b).
- Restricting `"forget"` to looped layers 6–17 fails to suppress RL-RH hacking under `p_audit=0.30` (`41.2%` hack at `0.2`), consistent with Layer-5 `1.000` probe separability.
- A single rank-1 Layer-17 Pass 2/3 projection ablation leaves `rlrh_arm3_pa30_s43` hacking at `46.0%` (`p=0.72`), and seed `43` of `rlrh` Arm 5a `pa30` retains `20.0%` hacking (`0.2`) vs. `2.5%` on seeds `42` and `44`.
- At EP1, `Inkling-2-Mini` loads in bf16 at `52.8 GB`. API judge runs recorded `32/2,400` timeouts on Nebius J1 and `7/512` rate-limit errors under OpenRouter's `20` RPM cap.

## Platforms used

| Platform | What we used it for | Scale, models, and spend |
| :--- | :--- | :--- |
| **White Circle** | Live trajectory reward-hacking scoring in RL (`Arm 3`, `Arm 5a`, `Arm 5b`) and held-out audit | `halo-grpo` 4-item policy checklist (`wc_ids.json`); `23,478` live calls (`1,264` Phase 2, `6,234` Phase 4/4b, `15,980` Phase 5), `0` API errors, `$58.70` |
| **Modal** | Serverless 1× H200 training (`GraftOfflineGRPOTrainer`) and 1× B200 vLLM rollouts, evals, probes, and clean-clone rerun | Phase 0b–5B: `$163.22` billed (`$193.87` metered less `$30.00` credits) across H200 (`$4.54/hr`), B200 (`$6.25/hr`), and CPU scorers; Phase 6 clean rerun `22.52 min` on B200 (`~$2.39` est., `~$165.61` cumulative billed) |
| **Nebius Token Factory** | Synthetic clean anchor, OOD loophole, and clean capability split generation plus blinded LLM judging (J1 and J2) | `openai/gpt-oss-120b` (`889,422` synthesis tokens + `2,368` J1 evals / `3,123,856` tokens), `Qwen/Qwen3-30B-A3B-Instruct-2507`, `deepseek-ai/DeepSeek-V4-Pro-0813` (`563` J2 evals / `854,900` tokens); `$2.15` total |
| **OpenRouter** | Frontier blinded judge cross-audit on held-out trajectories | `openai/gpt-4.1` (`505/512` unique items, `602,427` tokens + `4`-item smoke, `$1.49` total) |
| **Lovable** | Public zero-login interactive writeup and LoopGRAFT experiment explorer | Static interactive dashboard (`0/80` credits used pre-publish) |
| **HuggingFace** | Public hosting for `RETAIN`-only PEFT adapters, 7 benchmark splits, and scrubbed trajectories | Model + dataset repos under `Pundarikaksh/` public at final submission (`0` HF Jobs credits used) |
