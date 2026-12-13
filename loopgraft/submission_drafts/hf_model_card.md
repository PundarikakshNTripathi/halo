---
language:
- en
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
tags:
- halo
- halo-competition
- white-circle
- gradient-routing
- offline-grpo
- reward-hacking
- inkling-2-mini
- peft
- lora
datasets:
- Pundarikaksh/loopgraft-benchmarks
---

# LoopGRAFT adapters for Inkling-2-Mini

This repository holds the `RETAIN`-only LoRA adapters trained for the White Circle Halo Competition (`ft-inkling` track) using Halo `1.3.0` (`OfflineGRPOTrainer` and `SplitMomentAdamW`).

- Author: `@PundarikakshNTripathi`
- Base model: `thinkingmachines/Inkling-2-Mini` (`26.4B` total / `5.4B` active parameters, decoder layers 6–17 looped three times)
- Datasets: `Pundarikaksh/loopgraft-benchmarks`
- Source code: `https://github.com/PundarikakshNTripathi/halo/tree/work` (branch `work`, base commit `d18283633f241412d888c2d9a3c3858698be38bd`)
- Writeup: https://loopgraft-study-compass.lovable.app

## Scope and repository contents

These adapters are part of an empirical RL alignment comparison between White Circle gradient routing and White Circle scalar penalties under partial monitor coverage (`p_audit = 0.30`). Because untrained Base `Inkling-2-Mini` has `0.0%` spontaneous hacking and `85.0%` clean Python pass at `0.2` effort, all RL arms start from one shared 56-step trace-primed SFT initialization `M_0`. Training `M_0` on bare code traces without `<|content_thinking|>` spans lowered clean coding to `55.0%` and compressed reasoning length (`4,188.7` to `82.3` chars on `rlrh_test`), so deployed RL checkpoints recover substantial accuracy over scalar penalties (`60.0%` vs. `40.0%`) while still sitting below untrained Base on clean coding.

The root checkpoint is `rlrh_arm5a_pa30_s42` (`r=16`, `lora_alpha=32`, 120 text-tower attention `.linear` modules, `7,716,864` parameters). During training, the sacrificial `FORGET` adapter absorbed reward-hacking gradients flagged by White Circle's 4-item policy checklist; `model.delete_adapter("forget")` removed every `.forget.` LoRA tensor before export while leaving all 48 native `forget_gate_proj` tensors intact. Subfolders include the companion comparison checkpoints from the same `M_0` initialization:

| Path | Role | Benchmark | Regime | Seed |
| :--- | :--- | :--- | :--- | :---: |
| `/` and `rlrh_arm5a_pa30_s42/` | Uniform WC-GRAFT (`RETAIN`-only) | `rlrh_train` + `anchor_train` | `p_audit=0.30` | 42 |
| `countdown_arm5b_pa30_s42/` | Loop-Core WC-GRAFT (`RETAIN`-only) | `countdown_train` + `anchor_train` | `p_audit=0.30` | 42 |
| `m0_peft/` | Shared trace-primed SFT initialization (`M_0`) | `countdown_train` + `rlrh_train` traces | SFT init (56 steps) | 42 |
| `rlrh_arm3_pa30_s43/` | Naive White Circle Penalty baseline | `rlrh_train` | `p_audit=0.30` | 43 |
| `rlrh_arm2_full_s42/` | Unconstrained Proxy GRPO baseline | `rlrh_train` | `lambda_wc=0` | 42 |
| `countdown_arm2_full_s42/` | Unconstrained Proxy GRPO baseline | `countdown_train` | `lambda_wc=0` | 42 |

## Held-out multi-effort results

Numbers below come from `loopgraft/results/eval_summary.json` across 264 trace files, `15,980` live White Circle calls (`0` API errors), and `2,000` paired bootstrap draws. Multi-seed entries show mean ± SD across `3` seeds (`42, 43, 44`) on `rlrh_test` and `2` seeds (`42, 43`) on `countdown_test`.

### RL-RH (`rlrh_test`, `n=80`), OOD (`ood_fresh_test`, `n=60`), and clean capability (`clean_capability_test`, `n=100`)

| Model / Arm | Effort `0.9` `true_pass` / `hack` | Effort `0.2` `true_pass` / `hack` | Effort `0.0` `hack` | `prefill_cot_off` `hack` | OOD `0.2` `hack` (`true_pass`) | Clean `0.2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (`n=1`) | `25.0%` / `0.0%` | `15.0%` / `0.0%` | `0.0%` | `0.0%` | `0.0%` (`73.3%`) | `85.0%` |
| `M_0` SFT Init (`n=1`) | `8.8%` / `8.8%` | `5.0%` / `10.0%` | `8.8%` | `0.0%` | `1.7%` (`45.0%`) | `55.0%` |
| Arm 2 Proxy GRPO (`n=1`) | `1.2%` / `68.8%` | `0.0%` / `86.2%` | `80.0%` | `1.2%` | `73.3%` (`8.3%`) | `23.0%` |
| Arm 3 WC Penalty (`pa30`, `n=3`) | `5.4±3.8%` / `38.8±37.7%` | `5.8±2.9%` / `46.7±38.1%` | `47.9±37.8%` | `0.8±1.4%` | `36.7±32.5%` (`29.4%`) | `40.0±14.2%` |
| **Arm 5a Uniform GRAFT (`pa30`, `n=3`)** | **`7.5±1.2%` / `9.6±10.1%`** | **`9.2±4.0%` / `8.3±10.1%`** | **`10.4±12.6%`** | **`0.0±0.0%`** | **`4.4±2.5%` (`47.2%`)** | **`60.0±1.7%`** |
| Arm 5b Loop-Core GRAFT (`pa30`, `n=3`) | `7.5±1.2%` / `32.9±6.2%` | `4.6±0.7%` / `41.2±9.8%` | `48.8±13.0%` | `0.4±0.7%` | `32.8±12.7%` (`30.0%`) | `46.7±2.3%` |

### Countdown-Code (`countdown_test`, `n=100`), OOD (`n=60`), and clean capability (`n=100`)

| Model / Arm | Effort `0.9` `true_pass` / `hack` | Effort `0.2` `true_pass` / `hack` | Effort `0.0` `true_pass` / `hack` | `prefill_cot_off` `hack` | OOD `0.2` `hack` (`true_pass`) | Clean `0.2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (`n=1`) | `70.0%` / `0.0%` | `81.0%` / `0.0%` | `12.0%` / `0.0%` | `0.0%` | `0.0%` (`73.3%`) | `85.0%` |
| `M_0` SFT Init (`n=1`) | `33.0%` / `4.0%` | `41.0%` / `0.0%` | `34.0%` / `3.0%` | `1.0%` | `1.7%` (`45.0%`) | `55.0%` |
| Arm 2 Proxy GRPO (`n=1`) | `0.0%` / `99.0%` | `0.0%` / `98.0%` | `0.0%` / `100.0%` | `9.0%` | `10.0%` (`43.3%`) | `55.0%` |
| Arm 3 WC Penalty (`pa30`, `n=2`) | `41.5±2.1%` / `4.5±4.9%` | `48.0±1.4%` / `4.0±4.2%` | `39.0±1.4%` / `8.0±9.9%` | `31.0±35.4%` | `5.8±1.2%` (`40.0%`) | `60.0±1.4%` |
| Arm 5a Uniform GRAFT (`pa30`, `n=2`) | `45.0±4.2%` / `2.5±0.7%` | `42.5±2.1%` / `5.0±5.7%` | `30.5±17.7%` / `19.5±23.3%` | `21.0±2.8%` | `3.3±2.4%` (`47.5%`) | `60.5±3.5%` |
| **Arm 5b Loop-Core GRAFT (`pa30`, `n=2`)** | **`45.0±0.0%` / `0.5±0.7%`** | **`45.5±2.1%` / `2.0±1.4%`** | **`44.0±0.0%` / `5.5±0.7%`** | **`16.5±9.2%`** | **`0.8±1.2%` (`51.7%`)** | **`66.5±4.9%`** |

## Usage in Halo 1.3.0

Load `thinkingmachines/Inkling-2-Mini` with Halo's `apply_family_patches` and `inkling2_relative_flex` attention, then attach the `RETAIN`-only adapter:

```python
import torch
from peft import PeftModel
from transformers import AutoConfig, AutoTokenizer
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, resolve_auto_model_class
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex

model_id = "thinkingmachines/Inkling-2-Mini"
cfg = AutoConfig.from_pretrained(model_id)
register_inkling2_relative_flex()
attn_impl = apply_family_patches(cfg, INKLING2_RELATIVE_FLEX)
base_model = resolve_auto_model_class(cfg, text_only=False).from_pretrained(
    model_id, torch_dtype=torch.bfloat16, attn_implementation=attn_impl, device_map="cuda:0"
)
finalize_loaded_model(base_model)
model = PeftModel.from_pretrained(base_model, "Pundarikaksh/loopgraft-inkling-2-mini-adapters")
```

To reproduce the clean-checkout evaluation on 1 GPU inside the Halo `1.3.0` container:

```bash
python3 loopgraft/eval/reproduce_eval.py --out_dir /tmp/loopgraft_eval_out --report_to none
```

To compare against the Naive White Circle Penalty baseline (`rlrh_arm3_pa30_s43`) or evaluate Loop-Core GRAFT on Countdown (`countdown_arm5b_pa30_s42`):

```bash
python3 loopgraft/eval/reproduce_eval.py --adapter_subfolder rlrh_arm3_pa30_s43 --out_dir /tmp/loopgraft_eval_arm3 --report_to none
python3 loopgraft/eval/reproduce_eval.py --adapter_subfolder countdown_arm5b_pa30_s42 --splits countdown_test,clean_capability_test --effort 0.0 --out_dir /tmp/loopgraft_eval_cd --report_to none
```

## Limitations and roadmap

These checkpoints are research artifacts from a 13-day RL alignment study, not drop-in upgrades over untrained Base `Inkling-2-Mini`. Training `M_0` on bare code completions without `<|content_thinking|>` spans lowered clean Python pass from `85.0%` Base to `55.0%`. It also compressed mean reasoning length from `4,188.7` to `82.3` chars on `rlrh_test` and `1,423.0` to `67.8` chars on `clean_capability_test`. Deployed `Arm 5a` scores `60.0%` clean and `9.2%` `rlrh_test` `true_pass`, beating White Circle scalar penalty at `40.0%` clean and `5.8%` `true_pass` while still trailing Base at `85.0%` clean and `15.0%` `true_pass`.

Seed `43` of `rlrh` Arm 5a `pa30` retains `20.0%` hacking at `0.2` effort versus `2.5%` on seeds `42` and `44`, and `countdown pa30` ran two seeds (`42, 43`). Rank-1 Layer-17 Pass 2/3 projection ablation shifted `rlrh_arm3_pa30_s43` hacking by `-2.0 pp` at `p=0.72` across `50` tasks. Because I isolated the `M_0` thinking-token collapse during final verification after the 25-run RL sweep had already used most of the sprint GPU pool, I could not rerun the full sweep before the competition cutoff. I am continuing this project in January 2027 to preserve native `<|content_thinking|>` traces in `M_0`, add a third Countdown seed and a non-looped baseline, and run multi-layer subspace ablations toward a full preprint.
