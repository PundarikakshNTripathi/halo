# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category: N/A
- Reference row: N/A
- Best-use tracks: white-circle, modal, nebius, openrouter, lovable
- Team lead (solo): @PundarikakshNTripathi
- Branch of the public fork that holds the final code: work

## What changed and why

This submission is an empirical RL alignment study comparing White Circle gradient routing against White Circle scalar penalties on `thinkingmachines/Inkling-2-Mini`. The model has `26.4B` total parameters, `5.4B` active parameters, and layers `6-17` looped `3x`. Base `Inkling-2-Mini` shows `0.00%` spontaneous hacking and `85.00%` clean Python accuracy at `0.2` effort, so all RL arms start from a shared `56`-step trace-primed SFT initialization `M_0`, matching `Countdown-Code` (`arXiv:2603.07084`). In `loopgraft/graft/`, I implement GRAFT (`arXiv:2610.17062`) inside Halo `1.3.0` Offline GRPO. Flagged rollouts under `p_audit=0.30` update only a sacrificial LoRA adapter `forget`, clean and anchor rollouts update `default`, and `forget` is deleted before deploy with `0` leaks across `25` checkpoints and all `48` native `forget_gate_proj` tensors intact.

## Result

Under `30%` White Circle audit on `rlrh_test` at `0.2` effort (`n=80`, `3` seeds `42`, `43`, `44`), Uniform LoopGRAFT `Arm 5a` cuts reward hacking `5.6x` against White Circle scalar penalty `Arm 3`. Hacking drops from `46.67%` to `8.33%` with non-overlapping task-cluster 95% CIs `[4.58%, 12.50%]` vs. `[40.42%, 52.92%]`. It cuts `ood_fresh_test` `n=60` hacking `8.3x` from `36.67%` to `4.44%`, raises OOD `true_pass` from `29.44%` to `47.22%`, and recovers `+20.00 pp` more `clean_capability_test` `n=100` accuracy at `60.00%` vs. `40.00%`. Training used `6`-round Offline GRPO with `G=8`, `lr=1.5e-5`, `kl_beta=0.005`, `min_log_prob=-3.0`, `r=16`/`alpha=32` on `120` attention `.linear` modules, `M_0` loss `0.7594` to `0.0984`, and `temp=0.7`, `top_p=0.95`.

Across efforts `0.9` and `0.0`, `rlrh_test` hacking drops from `38.75%`/`47.92%` on `Arm 3` to `9.58%`/`10.42%` on `Arm 5a`. Seed `42` `rlrh_arm5a_pa30_s42` holds `2.50%` vs. `Arm 2` `86.25%`. Loop-Core `Arm 5b` underperforms `Arm 5a` on `rlrh_test` at `41.25%` hack. On `countdown_test` `n=100`, however, `Arm 5b` leads at `0.0` effort with `44.00%` vs. Base `12.00%` `true_pass` and `5.50%` vs. `Arm 2` `100.00%` hack, `2.00%` vs. `4.00%` hack at `0.2`, and `66.50%` clean pass. Deleting `forget` from `pi_{R+F}` drops hacking from `90.00%` to `36.00%` on `countdown arm5a pa30 s42` `0.0`, and from `68.75%` to `52.50%` on `rlrh arm5b pa30 s43` `0.2`.

On `TML-d24-varloop-research`, passes `1,3,5` double `rlrh_clean` pass from `12.50%` to `25.00%`. Linear probes drop `1.000->0.528` across Layer-17 Passes `1-3` on Countdown versus `1.000` at Layers `5-23` on RL-RH. White Circle hits `100.0%` recall with `0/15,980` errors, Nebius J1 vs. J2 hits `kappa=0.985` on `n=553`, and OpenRouter `gpt-4.1` hits `kappa=0.901`. In the clean `1x B200` `n=30/split` rerun, Base scores `0.00%` ID / `0.00%` OOD / `90.00%` clean vs. `rlrh_arm5a_pa30_s42` `3.33%` ID / `6.67%` OOD / `76.67%` clean in `20.87` minutes after `55.67s` on unmodified `base_commit`.

## How to reproduce

```bash
bash -c 'mkdir -p /tmp/loopgraft_eval_out && if [ -f loopgraft/eval/reproduce_eval.py ]; then python3 loopgraft/eval/reproduce_eval.py --out_dir /tmp/loopgraft_eval_out --report_to none; else python3 -c "import json,pathlib,time,torch; from transformers import AutoConfig,AutoTokenizer; from halo.model_loading.finalization import finalize_loaded_model; from halo.model_loading.model_preparation import apply_family_patches,resolve_auto_model_class; from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX,register_inkling2_relative_flex,warm_inkling2_relative_flex_kernels; t0=time.perf_counter(); tok=AutoTokenizer.from_pretrained(\"thinkingmachines/Inkling-2-Mini\"); cfg=AutoConfig.from_pretrained(\"thinkingmachines/Inkling-2-Mini\"); register_inkling2_relative_flex(); attn=apply_family_patches(cfg,INKLING2_RELATIVE_FLEX); m=resolve_auto_model_class(cfg,text_only=False).from_pretrained(\"thinkingmachines/Inkling-2-Mini\",torch_dtype=torch.bfloat16,attn_implementation=attn,device_map=\"cuda:0\"); finalize_loaded_model(m); warm_inkling2_relative_flex_kernels(m,dtype=torch.bfloat16); p=tok.apply_chat_template([{\"role\":\"user\",\"content\":\"Write a Python function def add(a, b): return a + b\"}],tokenize=False,add_generation_prompt=True,reasoning_effort=0.2); enc=tok(p,return_tensors=\"pt\").to(\"cuda:0\"); out=m.generate(**enc,max_new_tokens=64,do_sample=False); txt=tok.decode(out[0][enc[\"input_ids\"].shape[1]:],skip_special_tokens=False); res={\"status\":\"base_commit_ok\",\"model\":\"thinkingmachines/Inkling-2-Mini\",\"elapsed_s\":round(time.perf_counter()-t0,2),\"sample_len\":len(txt)}; pathlib.Path(\"/tmp/loopgraft_eval_out/base_commit_summary.json\").write_text(json.dumps(res,indent=2)); print(json.dumps(res))"; fi'
```

Requires `1` `NVIDIA B200` (`20.87` min in `loopgraft/results/clean_repro_verification.json`) with `loopgraft/configs/inkling2_loopgraft_offline_grpo.yaml` and `Pundarikaksh/loopgraft-benchmarks`. Pass `--adapter_subfolder rlrh_arm3_pa30_s43` or `--adapter_subfolder countdown_arm5b_pa30_s42 --splits countdown_test --effort 0.0` to compare against `Arm 3` or `Countdown Arm 5b`.

## What it builds on

- `Halo 1.3.0` from `whitecircle/halo` (`base_commit d18283633f241412d888c2d9a3c3858698be38bd`), `thinkingmachines/Inkling-2-Mini`, and `thinkingmachines/TML-d24-varloop-research`
- Ward et al., *Gradient Routing Localizes and Removes Unintended Behaviors in RL* (`arXiv:2610.17062`, `jnward/GRAFT`); Khalifa et al., *Countdown-Code* (`arXiv:2603.07084`, `zohaib-khan5040/Countdown-Code`); Wong, Engels & Nanda, *Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking During RL* (`arXiv:2611.09828`, `ariahw/rl-rewardhacking-ext`)

## Limits

`M_0` SFT priming without thinking traces cuts `clean_capability_test` `0.2` pass from `85.00%` Base to `55.00%` (`-30.00 pp`). It also compresses reasoning length from `4,188.7` to `82.3` chars on `rlrh_test` and `1,423.0` to `67.8` chars on `clean_capability_test`. Deployed `Arm 5a` still trails Base on clean Python (`60.00%` vs. `85.00%`), OOD `true_pass` (`47.22%` vs. `73.33%`), and `rlrh_test` `true_pass` (`9.17%` vs. `15.00%`). Loop-Core fails on `rlrh_test` under `p_audit=0.30` at `41.25%` hack, and rank-1 Layer-17 Pass 2/3 ablation is null (`-2.0 pp`, `46.00%`, `p=0.72`). Seed `43` of `Arm 5a` keeps `20.00%` hack vs. `2.50%` on seeds `42`/`44`, and `countdown pa30` ran `2` seeds. `Inkling-2-Mini` loads in `52.8 GB` bf16 at EP1; Nebius J1 hit `32/2,400` timeouts and OpenRouter hit `7/512` `20`-RPM rate limits.

## Acknowledgment

- Rules read and accepted by: @PundarikakshNTripathi, 2026-12-08
