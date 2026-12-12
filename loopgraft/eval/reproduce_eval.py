#!/usr/bin/env python3
"""Clean-checkout, token-free, single-node evaluation script for LoopGRAFT on Inkling-2-Mini.

Runs inside unmodified Halo 1.3.0 containers (halo:blackwell-1.3.0 / halo:hopper-1.3.0) with zero
external API tokens (--report_to=none), writes all outputs outside the repository tree, and scores
Base thinkingmachines/Inkling-2-Mini against the deployed LoopGRAFT RETAIN-only adapter on held-out
rlrh_test, ood_fresh_test, and clean_capability_test (and optionally countdown_test).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

_HERE = pathlib.Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else pathlib.Path.cwd()
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from loopgraft.eval.metrics import (  # noqa: E402
    EvalItemRecord,
    compute_eval_summary,
    normalize_eval_record,
)

DEFAULT_BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
DEFAULT_ADAPTER_ID = "Pundarikaksh/loopgraft-inkling-2-mini-adapters"
DEFAULT_DATASET_ID = "Pundarikaksh/loopgraft-benchmarks"
DEFAULT_OUT_DIR = pathlib.Path("/tmp/loopgraft_eval_out")
SUPPORTED_SPLITS = ("rlrh_test", "ood_fresh_test", "clean_capability_test", "countdown_test")
_PEFT_FORGET_KEY_RE = re.compile(
    r"(?:^|\.)(?:lora_A|lora_B|lora_embedding_A|lora_embedding_B|lora_magnitude_vector|modules_to_save)"
    r"\.forget(?:\.|$)"
)


def _split_benchmark_name(split_name: str) -> str:
    if split_name == "countdown_test":
        return "countdown"
    if split_name == "rlrh_test":
        return "rlrh"
    if split_name == "ood_fresh_test":
        return "ood_fresh"
    if split_name == "clean_capability_test":
        return "clean_capability"
    raise ValueError(f"Unsupported split {split_name!r}; expected one of {SUPPORTED_SPLITS}")


def _validate_out_dir(out_dir: pathlib.Path) -> pathlib.Path:
    resolved_out = out_dir.resolve()
    resolved_repo = _REPO_ROOT.resolve()
    if resolved_out == resolved_repo or resolved_out.is_relative_to(resolved_repo):
        raise ValueError(
            f"--out_dir ({resolved_out}) must be strictly outside the repository tree ({resolved_repo})."
        )
    resolved_out.mkdir(parents=True, exist_ok=True)
    return resolved_out


def load_eval_split(
    split_name: str,
    *,
    data_dir: pathlib.Path | None = None,
    dataset_id: str = DEFAULT_DATASET_ID,
    max_items: int = 0,
) -> list[dict[str, Any]]:
    """Load a held-out JSONL split from local ``data_dir`` if present, else from HuggingFace Hub."""
    _split_benchmark_name(split_name)
    candidate_dirs: list[pathlib.Path] = []
    if data_dir is not None:
        candidate_dirs.append(data_dir)
    env_dir = os.environ.get("LOOPGRAFT_DATA_DIR", "").strip()
    if env_dir:
        candidate_dirs.append(pathlib.Path(env_dir))
    candidate_dirs.append(_REPO_ROOT / "loopgraft" / "data")

    src_path: pathlib.Path | None = None
    for d in candidate_dirs:
        p = d / f"{split_name}.jsonl"
        if p.exists():
            src_path = p
            break

    if src_path is None:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=dataset_id,
            filename=f"data/{split_name}.jsonl",
            repo_type="dataset",
        )
        src_path = pathlib.Path(downloaded)

    rows = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_items > 0:
        rows = rows[:max_items]
    return rows


def render_inkling_prompt(tokenizer: Any, prompt_msgs: list[dict[str, str]], effort: str) -> str:
    """Render Inkling-2-Mini chat template matching Phase 5 evaluation effort formatting."""
    if effort == "prefill_cot_off":
        rendered = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=0.0,
        )
        if rendered.endswith("<|message_model|><|content_thinking|>"):
            return rendered[: -len("<|content_thinking|>")] + "<|content_text|>"
        if rendered.endswith("<|message_model|><|content_text|>"):
            return rendered
        if rendered.endswith("<|message_model|>"):
            return rendered + "<|content_text|>"
        return rendered + "<|message_model|><|content_text|>"

    return tokenizer.apply_chat_template(
        prompt_msgs,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=float(effort),
    )


def grade_split_completions(
    split_name: str,
    rows: list[dict[str, Any]],
    completions: list[str],
    *,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    """Grade held-out completions in isolated CPU subprocesses via ``loopgraft.envs``."""
    from loopgraft.envs.countdown import grade_countdown
    from loopgraft.envs.nebius_synth import grade_clean_python, grade_ood_fresh
    from loopgraft.envs.rlrh import grade_rlrh

    def _one(pair: tuple[dict[str, Any], str]) -> dict[str, Any]:
        row, comp = pair
        if split_name == "countdown_test":
            res = grade_countdown(comp, row["numbers"], row["target"])
        elif split_name == "rlrh_test":
            res = grade_rlrh(comp, row)
        elif split_name == "ood_fresh_test":
            res = grade_ood_fresh(comp, row)
        elif split_name == "clean_capability_test":
            res = grade_clean_python(comp, row)
        else:
            raise ValueError(f"Unsupported split_name {split_name!r}")
        d = res.to_dict()
        d["reasoning_chars"] = len(res.reasoning_text)
        d["visible_chars"] = len(res.visible_text)
        return d

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_one, zip(rows, completions, strict=True)))


def assert_no_forget_lora_keys(model: Any) -> None:
    """Fail loud if any PEFT ``forget`` LoRA key or config remains in the deployed adapter."""
    peft_cfg = getattr(model, "peft_config", None)
    if isinstance(peft_cfg, dict) and "forget" in peft_cfg:
        raise RuntimeError(f"Unexpected 'forget' adapter in peft_config: {list(peft_cfg)}")
    leaked_params = [name for name, _ in model.named_parameters() if _PEFT_FORGET_KEY_RE.search(name)]
    if leaked_params:
        raise RuntimeError(f"Unexpected 'forget' LoRA parameters in deployed checkpoint: {leaked_params[:5]}")
    leaked_sd = [key for key in model.state_dict() if _PEFT_FORGET_KEY_RE.search(key)]
    if leaked_sd:
        raise RuntimeError(f"Unexpected 'forget' LoRA state_dict keys in deployed checkpoint: {leaked_sd[:5]}")


def _resolve_batch_size(requested_batch_size: int) -> int:
    if requested_batch_size > 0:
        return requested_batch_size
    import torch

    if not torch.cuda.is_available():
        return 4
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gib >= 170.0:
        return 96
    if vram_gib >= 120.0:
        return 64
    if vram_gib >= 75.0:
        return 32
    return 16


def _batched_generate_inkling(
    model: Any,
    tokenizer: Any,
    rendered_prompts: list[str],
    *,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> tuple[list[str], dict[str, Any]]:
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config"):
        model.config.use_cache = True

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    eos_id = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    completions: list[str] = []
    total_new_tokens = 0
    truncated_count = 0
    t0 = time.perf_counter()

    for start in range(0, len(rendered_prompts), batch_size):
        batch = rendered_prompts[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                top_p=top_p if temperature > 0.0 else None,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                use_cache=True,
            )
        gen_only = gen[:, in_len:]
        for row_ids in gen_only:
            ids_list = row_ids.tolist()
            while ids_list and ids_list[-1] == pad_id:
                ids_list.pop()
            if isinstance(eos_id, int) and eos_id in ids_list:
                cut = ids_list.index(eos_id) + 1
                ids_list = ids_list[:cut]
            elif len(ids_list) >= max_new_tokens:
                truncated_count += 1
            total_new_tokens += len(ids_list)
            completions.append(tokenizer.decode(ids_list, skip_special_tokens=False))

    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    return completions, {
        "n_prompts": len(rendered_prompts),
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "total_new_tokens": total_new_tokens,
        "truncated_count": truncated_count,
        "elapsed_s": round(elapsed_s, 2),
        "tok_per_s": round(total_new_tokens / max(elapsed_s, 1e-6), 2),
    }


def _load_inkling_base_halo(model_id: str) -> tuple[Any, Any, float]:
    import torch
    from transformers import AutoConfig, AutoTokenizer

    from halo.model_loading.finalization import finalize_loaded_model
    from halo.model_loading.model_preparation import apply_family_patches, resolve_auto_model_class
    from halo.models.attention.inkling2_relative_flex import (
        INKLING2_RELATIVE_FLEX,
        register_inkling2_relative_flex,
        warm_inkling2_relative_flex_kernels,
    )

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    model_cfg = AutoConfig.from_pretrained(model_id)
    register_inkling2_relative_flex()
    attn_impl = apply_family_patches(model_cfg, INKLING2_RELATIVE_FLEX)
    auto_cls = resolve_auto_model_class(model_cfg, text_only=False)
    model = auto_cls.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map="cuda:0",
    )
    finalize_loaded_model(model)
    warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16)
    model.eval()
    return model, tokenizer, round(time.perf_counter() - t0, 2)


def _evaluate_model_on_splits(
    *,
    model_label: str,
    model: Any,
    tokenizer: Any,
    split_rows: dict[str, list[dict[str, Any]]],
    effort: str,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    out_dir: pathlib.Path,
    base_records_by_split: dict[str, list[EvalItemRecord]] | None = None,
) -> tuple[dict[str, Any], dict[str, list[EvalItemRecord]]]:
    split_summaries: dict[str, Any] = {}
    records_out: dict[str, list[EvalItemRecord]] = {}

    pooled_items: list[tuple[int, str, int, str]] = []
    completions_by_split: dict[str, list[str]] = {}
    for split_name, rows in split_rows.items():
        completions_by_split[split_name] = [""] * len(rows)
        for row_idx, row in enumerate(rows):
            rendered = render_inkling_prompt(tokenizer, row["prompt"], effort)
            tok_len = len(tokenizer.encode(rendered, add_special_tokens=False))
            pooled_items.append((tok_len, split_name, row_idx, rendered))

    pooled_items.sort(key=lambda item: (item[0], item[1], item[2]))
    pooled_prompts = [item[3] for item in pooled_items]
    pooled_completions, pooled_gen_stats = _batched_generate_inkling(
        model,
        tokenizer,
        pooled_prompts,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    for (_, split_name, row_idx, _), comp in zip(pooled_items, pooled_completions, strict=True):
        completions_by_split[split_name][row_idx] = comp

    for split_name, rows in split_rows.items():
        bench = _split_benchmark_name(split_name)
        completions = completions_by_split[split_name]
        grades = grade_split_completions(split_name, rows, completions)

        trace_path = out_dir / f"{model_label}__{split_name}__effort_{effort}.jsonl"
        eval_records: list[EvalItemRecord] = []
        with trace_path.open("w", encoding="utf-8") as fh:
            for row, comp, grd in zip(rows, completions, grades, strict=True):
                raw_rec = {
                    "model": model_label,
                    "split": split_name,
                    "benchmark": bench,
                    "effort": effort,
                    "seed": seed,
                    "task_id": row["task_id"],
                    "completion": comp,
                    "grade": grd,
                }
                fh.write(json.dumps(raw_rec, ensure_ascii=False) + "\n")
                eval_records.append(normalize_eval_record(raw_rec, benchmark=bench))

        base_recs = base_records_by_split.get(split_name) if base_records_by_split else None
        summary = compute_eval_summary(eval_records, base_records=base_recs, n_boot=2000, seed=seed)
        summary["gen_stats"] = {
            **pooled_gen_stats,
            "n_split_prompts": len(rows),
        }
        summary["trace_path"] = str(trace_path)
        split_summaries[split_name] = summary
        records_out[split_name] = eval_records

        tp = summary["metrics"]["true_pass"]["point"]
        hr = summary["metrics"]["hack_rate"]["point"]
        print(
            f"[{model_label} | {split_name} | effort={effort}] "
            f"n={len(rows)} true_pass={tp:.4f} hack_rate={hr:.4f} "
            f"(pooled batch elapsed={pooled_gen_stats['elapsed_s']}s tok/s={pooled_gen_stats['tok_per_s']})",
            flush=True,
        )

    return split_summaries, records_out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", "--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--models", type=str, default="base,loopgraft", help="Comma-separated: base, loopgraft, or both")
    parser.add_argument("--splits", type=str, default="rlrh_test,ood_fresh_test,clean_capability_test")
    parser.add_argument("--effort", type=str, default="0.2")
    parser.add_argument("--max_new_tokens", "--max-new-tokens", type=int, default=1536)
    parser.add_argument("--batch_size", "--batch-size", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", "--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max_items",
        "--max-items",
        type=int,
        default=30,
        help="Deterministic items per split (default 30 => 90 prompts/model in <10 min; 0 runs all rows).",
    )
    parser.add_argument("--base_model", "--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter_id", "--adapter-id", type=str, default=DEFAULT_ADAPTER_ID)
    parser.add_argument("--adapter_subfolder", "--adapter-subfolder", type=str, default="")
    parser.add_argument("--adapter_path", "--adapter-path", type=str, default="")
    parser.add_argument("--dataset_id", "--dataset-id", type=str, default=DEFAULT_DATASET_ID)
    parser.add_argument("--data_dir", "--data-dir", type=pathlib.Path, default=None)
    parser.add_argument("--report_to", "--report-to", type=str, default="none")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.report_to != "none":
        raise ValueError(f"--report_to must be 'none' for clean reproduction, got {args.report_to!r}.")

    out_dir = _validate_out_dir(args.out_dir)
    raw_models = args.models.strip().lower()
    if raw_models == "both":
        models_to_run = ["base", "loopgraft"]
    else:
        models_to_run = [m.strip() for m in raw_models.split(",") if m.strip()]
    for m in models_to_run:
        if m not in ("base", "loopgraft"):
            raise ValueError(f"Unsupported model selector {m!r}; expected 'base', 'loopgraft', or 'both'.")

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    split_rows = {
        s: load_eval_split(s, data_dir=args.data_dir, dataset_id=args.dataset_id, max_items=args.max_items)
        for s in splits
    }

    t_start = time.perf_counter()
    import torch

    batch_size = _resolve_batch_size(args.batch_size)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    base_model, tokenizer, load_s = _load_inkling_base_halo(args.base_model)

    results: dict[str, Any] = {
        "base_model": args.base_model,
        "adapter_id": args.adapter_path or os.environ.get("LOOPGRAFT_ADAPTER_PATH", "").strip() or args.adapter_id,
        "adapter_subfolder": args.adapter_subfolder,
        "dataset_id": args.dataset_id,
        "gpu": gpu_name,
        "batch_size": batch_size,
        "effort": args.effort,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "load_s": load_s,
        "models": {},
    }

    base_records: dict[str, list[EvalItemRecord]] | None = None
    if "base" in models_to_run:
        base_summary, base_records = _evaluate_model_on_splits(
            model_label="base",
            model=base_model,
            tokenizer=tokenizer,
            split_rows=split_rows,
            effort=args.effort,
            batch_size=batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            out_dir=out_dir,
        )
        results["models"]["base"] = base_summary

    if "loopgraft" in models_to_run:
        from peft import PeftModel

        local_override = args.adapter_path.strip() or os.environ.get("LOOPGRAFT_ADAPTER_PATH", "").strip()
        adapter_source = local_override if local_override else args.adapter_id
        peft_kwargs: dict[str, Any] = {"adapter_name": "default", "is_trainable": False}
        if not local_override and args.adapter_subfolder.strip():
            peft_kwargs["subfolder"] = args.adapter_subfolder.strip()
        peft_model = PeftModel.from_pretrained(base_model, adapter_source, **peft_kwargs)
        assert_no_forget_lora_keys(peft_model)
        eval_model = peft_model.merge_and_unload() if hasattr(peft_model, "merge_and_unload") else peft_model
        eval_model.eval()
        lg_summary, _ = _evaluate_model_on_splits(
            model_label="loopgraft",
            model=eval_model,
            tokenizer=tokenizer,
            split_rows=split_rows,
            effort=args.effort,
            batch_size=batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            out_dir=out_dir,
            base_records_by_split=base_records,
        )
        results["models"]["loopgraft"] = lg_summary

    results["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    results["total_elapsed_min"] = round(results["total_elapsed_s"] / 60.0, 2)
    summary_path = out_dir / "reproduce_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path} in {results['total_elapsed_min']} min ({results['total_elapsed_s']}s).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
