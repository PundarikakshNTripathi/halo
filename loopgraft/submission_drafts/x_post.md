# X Thread Draft for LoopGRAFT

Publish only after Final Public One-Way Door approval. Replace `<LOVABLE_URL>` with the live zero-login Lovable writeup URL before posting. Every post below is verified under 280 characters (with X t.co URLs counted as 23 chars each).

## Post 1 (Hook + Main Result)
**Attach:** `loopgraft/submission_drafts/assets/fig2_partial_oversight_dissociation.png`

```text
Penalizing reward hacking fails when a monitor audits only 30% of RL rollouts.

On @thinkymachines Inkling-2-Mini in @whitecircle Halo 1.3.0, LoopGRAFT routes flagged gradients into a sacrificial LoRA and deletes it: 5.6x less hacking, +20 pp clean pass.

<LOVABLE_URL>
```

## Post 2 (How LoopGRAFT Works)
**Attach:** `loopgraft/submission_drafts/assets/fig1_method_loopgraft.png`

```text
1/ We adapt GRAFT (arXiv:2610.17062) to Halo 1.3.0 Offline GRPO:

- RETAIN ("default") trains on clean + anchor rollouts
- Flagged rollouts send 0.0x grad to RETAIN and 2.0x to FORGET via SplitMomentAdamW
- Delete "forget" before deploy (0/25 leaks, 48 native gates intact)
```

## Post 3 (The Double Dissociation Under 30% Audit)
**Attach:** *(none; refers back to Post 1 chart)*

```text
2/ Inkling-2-Mini loops layers 6-17 3x per token. Uniform vs Loop-Core FORGET splits by task at p_audit=0.30:

- RL-RH (3 seeds): Uniform 8.3% vs Penalty 46.7% hack; OOD 4.4% vs 36.7%; Clean 60% vs 40%
- Countdown (2 seeds): Loop-Core 2.0% hack, 44.0% pass at 0.0 (+32 pp)
```

## Post 4 (Mechanistic Probes + CoT Ablation)
**Attach:** `loopgraft/submission_drafts/assets/fig3_mechanistic_probes_and_cot.png`

```text
3/ Layer probes explain why Loop-Core stops Countdown yet misses RL-RH:

- Countdown AUROC drops from 1.000 (L5 / L17 Pass 1) to 0.528 by Pass 3; hacking rises with CoT off
- RL-RH AUROC stays 1.000 from L5 to L23 and collapses with CoT off, leaking outside layers 6-17
```

## Post 5 (Causal Ablation & 4-Monitor Blinded Audit)
**Attach:** `loopgraft/submission_drafts/assets/fig4_ablation_and_4monitor_audit.png`

```text
4/ Deleting "forget" drops hacking -54.0 pp on Countdown 0.0 and -16.2 pp on RL-RH 0.2.

Blinded audit across 15,980 White Circle checks (0 errors, 100% recall), Nebius gpt-oss-120b + DeepSeek-V4-Pro (kappa=0.985), and OpenRouter gpt-4.1 (kappa=0.901 vs GT).
```

## Post 6 (Limitations & Null Results)
**Attach:** *(none)*

```text
5/ Limitations and null results:

- SFT trace priming cuts clean Python from 85% Base to 55%; RL restores it to 60-66.5%
- Rank-1 L17 Pass 2/3 ablation shifts RL-RH hacking -2.0 pp (p=0.72), showing distributed features
- Arm 5a seed 43 retains 20% hack vs 2.5% on s42/s44
```

## Post 7 (Open Artifacts & Reproducibility)
**Attach:** *(none)*

```text
6/ Adapters, 7 disjoint splits (0 overlap), Halo 1.3.0 code, and a token-free 1x B200 reproduce script (<21 min) are open:

Writeup: <LOVABLE_URL>
Model: https://huggingface.co/Pundarikaksh/loopgraft-inkling-2-mini-adapters
Data: https://huggingface.co/datasets/Pundarikaksh/loopgraft-benchmarks
Code: https://github.com/PundarikakshNTripathi/halo
```
