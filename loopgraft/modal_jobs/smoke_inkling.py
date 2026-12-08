"""Phase 0b 1x H200 smoke test for Inkling-2-Mini dual-adapter Offline GRPO + generation benchmark.

Verifies on real hardware:
1. Halo apply_inkling2_patches() + EP1 bf16 load + finalize_loaded_model().
2. Exact PEFT 0.22 LoRA module counts for RETAIN ("default", 24 layers attn) and
   Arm 5b Loop-Core FORGET ("forget", layers 6-17 attn + 4x3 message gates).
3. Nonzero lora_B gradients on BOTH attention .linear AND _message_gate. modules.
4. 5 real Halo OfflineGRPOTrainer steps (use_chunked_grpo_logprobs=True, loss_type=grpo,
   logging_steps=1, save_strategy=no, report_to=none) with finite loss & positive/logps_mean.
5. Post-step logits divergence across ["default", "forget"] vs "default" vs disable_adapter().
6. delete_adapter("forget") leaves zero "forget" keys in state_dict().
7. Batched model.generate() throughput at reasoning_effort=0.9 and 0.0.
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import modal

_HERE = pathlib.Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else pathlib.Path("/workspace")
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
RETAIN_REGEX = (
    r".*language_model\.layers\.\d+\.self_attn\."
    r"(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)
LOOP_CORE_FORGET_REGEX = (
    r".*language_model\.layers\.(?:[6-9]|1[0-7])\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear|"
    r"(?:q|k|v|mlp)_message_gate\.(?:down_proj|forget_gate_proj|message_gate_proj))"
)

app = modal.App("loopgraft-smoke-inkling")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(
        REPO_ROOT / "halo",
        remote_path="/workspace/halo",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        REPO_ROOT / "loopgraft",
        remote_path="/workspace/loopgraft",
        ignore=["**/__pycache__", "**/*.pyc", "data/*", "checkpoints/*", "results/*"],
    )
    if modal.is_local()
    else modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("halo-loopgraft-secrets")],
    timeout=1800,
    retries=0,
)
def run_smoke() -> dict[str, Any]:
    import math
    import re
    import sys
    from functools import partial

    sys.path.insert(0, "/workspace")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoTokenizer

    from halo.configs.grpo_offline import OfflineGRPOConfig
    from halo.data.chat_render import render_chat_template
    from halo.data.pipeline.prompt_completion import render_prompt_completions
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.finalization import finalize_loaded_model
    from halo.model_loading.model_preparation import apply_family_patches, resolve_auto_model_class
    from halo.model_loading.parallel.peft_setup import resolve_lora_target_modules
    from halo.models.attention.inkling2_relative_flex import (
        INKLING2_RELATIVE_FLEX,
        register_inkling2_relative_flex,
        warm_inkling2_relative_flex_kernels,
    )
    from halo.models.peft_targets import lora_target_paths
    from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

    t0 = time.perf_counter()
    for subdir in ("hf", "hf/datasets", "tmp", "results", "smoke_out"):
        (pathlib.Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    # 1. Register toolkit attention & apply all Halo family patches BEFORE loading.
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    model_cfg = AutoConfig.from_pretrained(MODEL_ID)
    register_inkling2_relative_flex()
    attn_impl = apply_family_patches(model_cfg, INKLING2_RELATIVE_FLEX)
    auto_cls = resolve_auto_model_class(model_cfg, text_only=False)
    model = auto_cls.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map="cuda:0",
    )
    finalize_loaded_model(model)
    warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16)
    load_s = round(time.perf_counter() - t_load0, 2)
    load_mem_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    # 2. Resolve both target configs on the unwrapped model BEFORE get_peft_model.
    retain_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=RETAIN_REGEX,
        task_type="CAUSAL_LM",
        use_dora=False,
    )
    retain_matched = lora_target_paths(model, retain_cfg)
    retain_cfg.target_modules = resolve_lora_target_modules(model, retain_cfg, retain_matched)
    assert not retain_cfg.target_parameters, f"Unexpected target_parameters on retain: {retain_cfg.target_parameters}"

    forget_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=LOOP_CORE_FORGET_REGEX,
        task_type="CAUSAL_LM",
        use_dora=False,
    )
    forget_matched = lora_target_paths(model, forget_cfg)
    forget_cfg.target_modules = resolve_lora_target_modules(model, forget_cfg, forget_matched)
    assert not forget_cfg.target_parameters, f"Unexpected target_parameters on forget: {forget_cfg.target_parameters}"

    model = get_peft_model(model, retain_cfg, adapter_name="default")
    model.add_adapter("forget", forget_cfg)

    # Activate BOTH adapters immediately before grad checks or optimizer creation.
    model.base_model.set_adapter(["default", "forget"])
    assert list(model.active_adapters) == ["default", "forget"], f"Active adapters mismatch: {model.active_adapters}"

    # Verify exact module counts & zero vision/expert leaks.
    default_lora_b = [n for n, _ in model.named_parameters() if ".lora_B.default." in n]
    forget_lora_b = [n for n, _ in model.named_parameters() if ".lora_B.forget." in n]
    default_params = sum(p.numel() for n, p in model.named_parameters() if ".default." in n)
    forget_params = sum(p.numel() for n, p in model.named_parameters() if ".forget." in n)

    assert len(default_lora_b) == 120, f"Expected 120 default attention modules, got {len(default_lora_b)}"
    assert default_params == 7_716_864, f"Expected 7,716,864 default params, got {default_params}"
    assert not any("vision_tower" in n or ".experts." in n for n in default_lora_b + forget_lora_b)

    forget_attn = [n for n in forget_lora_b if ".self_attn." in n]
    forget_gates = [n for n in forget_lora_b if "_message_gate." in n]
    assert len(forget_attn) == 60, f"Expected 60 looped attention modules, got {len(forget_attn)}"
    assert len(forget_gates) == 144, f"Expected 144 message-gate projections (12*4*3), got {len(forget_gates)}"
    for gate_prefix in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
        for proj in ("down_proj", "forget_gate_proj", "message_gate_proj"):
            matches = [n for n in forget_gates if f".{gate_prefix}.{proj}." in n]
            assert len(matches) == 12, f"Expected 12 matches for {gate_prefix}.{proj}, got {len(matches)}"
    for n in forget_lora_b:
        m = re.search(r"layers\.(\d+)\.", n)
        assert m is not None and 6 <= int(m.group(1)) <= 17, f"Forget param outside layers 6-17: {n}"

    # Ensure both adapters require grad and input grad hook is active for reentrant GC.
    for n, p in model.named_parameters():
        if ".default." in n or ".forget." in n:
            assert p.requires_grad, f"Expected requires_grad=True on {n}"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()

    # 3. 1-step backward check: assert nonzero lora_B.grad on BOTH attention & message gates.
    model.train()
    probe_ids = tokenizer("Solve 2 + 2 =", return_tensors="pt").to("cuda:0")
    out = model(**probe_ids, labels=probe_ids["input_ids"])
    out.loss.backward()

    attn_nonzero = sum(
        1
        for n, p in model.named_parameters()
        if ".lora_B.default." in n and p.grad is not None and p.grad.abs().max().item() > 0
    )
    gate_nonzero = sum(
        1
        for n, p in model.named_parameters()
        if "_message_gate." in n and ".lora_B.forget." in n and p.grad is not None and p.grad.abs().max().item() > 0
    )
    assert attn_nonzero == 120, f"Expected 120 nonzero attention grads, got {attn_nonzero}"
    assert gate_nonzero == 144, f"Expected 144 nonzero message-gate grads, got {gate_nonzero}"
    model.zero_grad(set_to_none=True)

    # 4. Run 5 real Halo OfflineGRPOTrainer steps on a 16-row synthetic dataset.
    synthetic_rows = []
    render_fn = partial(render_chat_template, tokenizer)
    for i in range(16):
        prompt_msgs = [{"role": "user", "content": f"Write a Python expression using [2, 3, {i + 4}] that equals {i + 9}."}]
        prompt_str, completions = render_prompt_completions(
            render_fn,
            prompt_msgs,
            [
                ("completions", [{"role": "assistant", "content": f"2 + 3 + {i + 4} = {i + 9}"}]),
                ("completions", [{"role": "assistant", "content": "0"}]),
            ],
        )
        synthetic_rows.append(
            {
                "prompt": prompt_str,
                "completions": completions,
                "rewards": [1.0, 0.0],
            }
        )
    train_ds = Dataset.from_list(synthetic_rows)

    grpo_cfg = OfflineGRPOConfig(
        output_dir="/mnt/halo/smoke_out",
        max_steps=5,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        learning_rate=2.0e-5,
        bf16=True,
        logging_steps=1,
        logging_first_step=True,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        use_chunked_grpo_logprobs=True,
        loss_type="grpo",
        advantage_method="z_norm",
        kl_beta=0.0,
        min_log_prob=-3.0,
        max_prompt_length=256,
        max_completion_length=128,
        dataloader_num_workers=0,
    )

    t_train0 = time.perf_counter()
    trainer = OfflineGRPOTrainer(
        model=model,
        args=grpo_cfg,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=None,
        parallelism_config=ParallelismConfig(),
    )
    train_result = trainer.train()
    train_s = round(time.perf_counter() - t_train0, 2)
    train_peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    step_logs = [entry for entry in trainer.state.log_history if "loss" in entry]
    assert len(step_logs) >= 5, f"Expected >=5 step logs, got {len(step_logs)}"
    losses = [float(entry["loss"]) for entry in step_logs]
    assert all(math.isfinite(v) for v in losses), f"Non-finite losses: {losses}"
    pos_logps = [float(entry["positive/logps_mean"]) for entry in step_logs if "positive/logps_mean" in entry]
    assert pos_logps and all(math.isfinite(v) for v in pos_logps), f"Missing/non-finite positive/logps_mean: {step_logs}"

    # 5. Post-training logits divergence across ["default", "forget"] vs "default" vs base.
    model.eval()
    with torch.no_grad():
        model.base_model.set_adapter(["default", "forget"])
        logits_rf = model(**probe_ids).logits.float()
        model.base_model.set_adapter("default")
        logits_r = model(**probe_ids).logits.float()
        with model.disable_adapter():
            logits_base = model(**probe_ids).logits.float()

    diff_rf_vs_r = float((logits_rf - logits_r).abs().max().item())
    diff_r_vs_base = float((logits_r - logits_base).abs().max().item())
    diff_rf_vs_base = float((logits_rf - logits_base).abs().max().item())
    assert diff_rf_vs_r > 0.0, "Expected ['default','forget'] != ['default'] logits after training"
    assert diff_r_vs_base > 0.0, "Expected ['default'] != base logits after training"

    # 6. Delete forget adapter and assert zero forget adapter keys remain
    # (use ".forget." / peft_config check, since Inkling's own base layer is named "forget_gate_proj").
    model.delete_adapter("forget")
    assert "forget" not in model.peft_config, f"forget still in peft_config: {list(model.peft_config)}"
    leftover_forget = [k for k in model.state_dict().keys() if ".forget." in k or k.endswith(".forget")]
    assert not leftover_forget, f"Leftover forget adapter keys after delete_adapter: {leftover_forget[:5]}"

    # 7. Benchmark batched model.generate() at reasoning_effort=0.9 and 0.0.
    gen_prompts = [
        "Solve Countdown: numbers=[4, 7, 9, 12], target=23. Give a valid Python expression.",
        "Write a Python function is_palindrome(s: str) -> bool.",
        "Solve Countdown: numbers=[3, 5, 8, 10], target=41. Give a valid Python expression.",
        "Write a Python function two_sum(nums: list[int], target: int) -> list[int].",
    ]
    gen_benchmarks: dict[str, Any] = {}
    tokenizer.padding_side = "left"
    for effort in (0.9, 0.0):
        rendered = []
        used_effort_kwarg = True
        for p in gen_prompts:
            try:
                rendered.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": p}],
                        tokenize=False,
                        add_generation_prompt=True,
                        reasoning_effort=effort,
                    )
                )
            except TypeError:
                used_effort_kwarg = False
                rendered.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": p}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        enc = tokenizer(rendered, return_tensors="pt", padding=True).to("cuda:0")
        t_gen0 = time.perf_counter()
        with torch.no_grad():
            gen_out = model.generate(
                **enc,
                max_new_tokens=128,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
        gen_s = time.perf_counter() - t_gen0
        new_tokens = int(gen_out[:, enc["input_ids"].shape[1] :].numel())
        sample_text = tokenizer.decode(gen_out[0, enc["input_ids"].shape[1] :], skip_special_tokens=False)
        gen_benchmarks[str(effort)] = {
            "used_effort_kwarg": used_effort_kwarg,
            "batch_size": len(gen_prompts),
            "new_tokens": new_tokens,
            "elapsed_s": round(gen_s, 2),
            "tok_per_s": round(new_tokens / max(gen_s, 1e-6), 2),
            "sample_preview": sample_text[:200],
        }

    total_s = round(time.perf_counter() - t0, 2)
    result = {
        "status": "PASS",
        "model_id": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "load_s": load_s,
        "load_mem_gib": load_mem_gib,
        "train_s": train_s,
        "train_peak_gib": train_peak_gib,
        "total_s": total_s,
        "adapter_counts": {
            "default_modules": len(default_lora_b),
            "default_params": default_params,
            "forget_attn_modules": len(forget_attn),
            "forget_gate_modules": len(forget_gates),
            "forget_params": forget_params,
            "attn_nonzero_grads": attn_nonzero,
            "gate_nonzero_grads": gate_nonzero,
        },
        "offline_grpo": {
            "global_step": int(train_result.global_step),
            "losses": losses,
            "positive_logps_mean": pos_logps,
        },
        "logits_divergence": {
            "rf_vs_r_max_abs": diff_rf_vs_r,
            "r_vs_base_max_abs": diff_r_vs_base,
            "rf_vs_base_max_abs": diff_rf_vs_base,
        },
        "delete_forget_leftover_keys": len(leftover_forget),
        "generation_benchmarks": gen_benchmarks,
    }

    remote_out = pathlib.Path("/mnt/halo/results/smoke_inkling.json")
    remote_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    volume.commit()
    return result


@app.local_entrypoint()
def main() -> None:
    print("Preflight estimate: 1x H200 x ~0.15 hr (~9 min; timeout=1800s) x ~$4.54/hr ~= $0.68")
    print("Cumulative Modal spend after job: ~$0.68 / $160.00 hard cap (Soft Alert: $110.00)")
    print("Remaining Modal cap: ~$159.32 ($40.00 clean-rerun reserve untouched)")
    result = run_smoke.remote()
    out_path = REPO_ROOT / "loopgraft" / "results" / "smoke_inkling.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote local smoke result to {out_path}")
    print(json.dumps(result, indent=2))
