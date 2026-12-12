# X Post Draft

Publish only after user approval at the Final One-Way Door.

## Primary Post

Limit 280 chars; fill `<LOVABLE_URL>` and `<HF_MODEL_URL>` at publish.

Reward penalties fail once monitor coverage drops below 100%.

With @whitecircle Halo 1.3.0 on @thinkymachines Inkling-2-Mini, LoopGRAFT routes flagged RL gradients into a sacrificial LoRA and deletes it at deploy: 5.6x less hacking (`8.3%` vs `46.7%`) and `+20 pp` clean coding.

Writeup: <LOVABLE_URL>
Adapters: <HF_MODEL_URL>

## Optional Reply Thread

1/ Uniform vs. Loop-Core gradient routing reveals a double dissociation on Inkling-2-Mini across layers 6-17 looped 3x:
- Uniform GRAFT wins RL-RH under 30% audit: `8.3%` vs `46.7%` hack, `4.4%` vs `36.7%` OOD hack, and `60%` vs `40%` clean capability across 3 seeds.
- Loop-Core GRAFT wins Countdown: `2.0%` hack, `44.0%` pass at `0.0` effort (`+32 pp` vs base), and `66.5%` clean.

2/ Layer-by-layer linear probes explain why:
- On Countdown, hack-intent AUROC drops from `1.000` at Layer 5 / Layer 17 Pass 1 to `0.528` by Pass 3, so looping layers trap it.
- On RL-RH, AUROC is `1.000` at every depth from Layer 5 to Layer 23, leaking past Loop-Core under 30% oversight.

3/ Verified by `15,980` live White Circle checks with `0` API errors, plus blinded audits from Nebius `gpt-oss-120b` / `DeepSeek-V4-Pro-0813` (`kappa=0.985`) and OpenRouter `gpt-4.1` (`kappa=0.901` vs ground truth).
Adapters, 7 disjoint dataset splits, and Halo 1.3.0 reproduce code are open.
