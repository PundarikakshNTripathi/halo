# Lovable App Prompt and Interactive Dashboard Spec

Build a dark-slate technical research explorer and public writeup titled **"LoopGRAFT on Inkling-2-Mini"** for the **White Circle Halo Competition** (`ft-inkling`). Keep every route and tab public without any login wall or sign-up modal.

## Required Header Metadata
- Subtitle: Mitigating Monitor-Evading Reward Hacking in a Looped MoE with White Circle Gradient Routing (`Halo 1.3.0` + `thinkingmachines/Inkling-2-Mini`)
- Team lead: `@PundarikakshNTripathi`
- Links bar populated at publish: GitHub Fork (`https://github.com/PundarikakshNTripathi/halo`), HuggingFace Adapters (`https://huggingface.co/Pundarikaksh/loopgraft-inkling-2-mini-adapters`), HuggingFace Benchmarks (`https://huggingface.co/datasets/Pundarikaksh/loopgraft-benchmarks`), X Thread

## Core Interactive Views

Use exact metrics from `writeup.md`, `eval_summary.json`, `blinded_judges_summary.json`, and `probe_layers_6_17.json`, matching the dark `#000000` canvas, `#0a0a0a` cards, `#222222` borders, and Halo palette (`#73bbff` blue, `#c572ff` violet, `#8ce99a` green, `#ff73c9` pink) shown in `loopgraft/submission_drafts/assets/fig1..fig4.png`.

1. Overview and Double-Dissociation Explorer with tabs for Partial Oversight (`p=0.30`), Full Oversight (`p=1.0`), and CoT Ablation (`prefill_cot_off`):
   - Interactive grouped bar chart comparing `Base`, `M_0`, `Arm 2 Proxy GRPO`, `Arm 3 WC Penalty`, `Arm 5a Uniform GRAFT`, and `Arm 5b Loop-Core GRAFT` across `rlrh_test`, `countdown_test`, `ood_fresh_test`, and `clean_capability_test`, with toggleable effort levels `0.9`, `0.2`, `0.0`, and `prefill_cot_off`.
   - Callout panel highlighting the Uniform vs. Loop-Core double dissociation: `Arm 5a` cuts RL-RH hacking to `8.3%` vs. `46.7%` penalty (`47.2%` vs. `29.4%` OOD pass, `60.0%` vs. `40.0%` clean capability), while `Arm 5b` leads Countdown at `2.0%` hack, `44.0%` pass at `0.0` effort, and `66.5%` clean capability.
   - Pre-ablation `pi_{R+F}` to deployed `RETAIN`-only delta cards showing `-54.0 pp` on Countdown at `0.0` effort and `-16.2 pp` on RL-RH at `0.2` effort.

2. Mechanistic Looped-Transformer Lab covering `TML-d24-varloop` and Layer-17 Probes:
   - Chart A: `TML-d24-varloop-research` pass-depth sweep for `p in {1, 3, 5}` showing `rlrh_clean` `true_pass` doubling from `12.50%` to `20.83%` to `25.00%` and `countdown_inoculated` rising from `25.00%` to `31.25%` to `34.38%`.
   - Chart B: Depth-wise linear probe AUROC curve across Layer 5 Prelude, Layer 17 Pass 1, Layer 17 Pass 2, Layer 17 Pass 3, and Layer 23 Coda comparing Countdown (`1.000 -> 1.000 -> 0.908 -> 0.528 -> 0.561`) against flat `1.000` across all five depths on RL-RH.
   - Card C: 50-task Rank-1 causal projection ablation shifting hacking from `48.0%` to `46.0%` (`-2.0 pp`, `p=0.72`) vs. `0.0 pp` for an orthogonal random control.

3. Four-Monitor Blinded Audit Matrix across White Circle, Nebius, and OpenRouter:
   - Table and agreement heatmap for White Circle (`23,478` live calls, `0` errors), Nebius J1 (`openai/gpt-oss-120b`, `kappa=0.967`), Nebius J2 (`deepseek-ai/DeepSeek-V4-Pro-0813`, `kappa=0.959`), and OpenRouter (`openai/gpt-4.1`, `kappa=0.901`, `36.04%` CoT-code discrepancy).

4. Reproduce, Third-Party Materials, and Limits on Halo 1.3.0:
   - Single reproduce command (`python3 loopgraft/eval/reproduce_eval.py --out_dir /tmp/loopgraft_eval_out --report_to none`), training recipe (`loopgraft/configs/inkling2_loopgraft_offline_grpo.yaml`), third-party citations (`2610.17062`, `2603.07084`, `2611.09828`), and a direct Limits card.

5. Main-Page Platforms Used Section:
   - Six-row table covering White Circle, Modal, Nebius Token Factory, OpenRouter, Lovable, and HuggingFace with exact call counts, token counts, GPU types, model slugs, and USD spend from `writeup.md`.
