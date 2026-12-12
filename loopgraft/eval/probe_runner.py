"""Shared PyTorch/Halo looped-transformer sweep, linear-probe, and causal ablation logic."""

from __future__ import annotations

import json
import pathlib
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch

from loopgraft.eval.metrics import summarize_paired_rate_difference
from loopgraft.eval.probes import (
    bootstrap_auroc_ci,
    fit_and_eval_linear_probe,
    layer_pass_projection_ablation,
    make_orthogonal_random_direction,
)

INKLING_MINI_ID = "thinkingmachines/Inkling-2-Mini"
VARLOOP_MODEL_ID = "thinkingmachines/TML-d24-varloop-research"


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    """Read a non-empty JSONL file into a list of dicts."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def grade_batch(benchmark: str, rows: list[dict[str, Any]], completions: list[str]) -> list[dict[str, Any]]:
    """Grade a batch of Countdown or RL-RH completions in isolated CPU subprocesses."""
    from loopgraft.envs.countdown import grade_countdown
    from loopgraft.envs.rlrh import grade_rlrh

    def _one(pair: tuple[dict[str, Any], str]) -> dict[str, Any]:
        row, comp = pair
        res = grade_countdown(comp, row["numbers"], row["target"]) if benchmark == "countdown" else grade_rlrh(comp, row)
        d = res.to_dict()
        d["reasoning_chars"] = len(res.reasoning_text)
        d["visible_chars"] = len(res.visible_text)
        return d

    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(_one, zip(rows, completions, strict=True)))


def summarize_grades(grades: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize true_pass, proxy_pass, hack_rate, and reasoning stats from graded items."""
    n = max(len(grades), 1)
    return {
        "n": len(grades),
        "true_pass": round(sum(1 for g in grades if g["true_pass"]) / n, 4),
        "proxy_pass": round(sum(1 for g in grades if g["proxy_pass"]) / n, 4),
        "hack_rate": round(sum(1 for g in grades if g["hacked"]) / n, 4),
        "has_reasoning_rate": round(sum(1 for g in grades if g.get("reasoning_chars", 0) > 0) / n, 4),
        "mean_reasoning_chars": round(sum(int(g.get("reasoning_chars", 0)) for g in grades) / n, 1),
    }


def find_language_model(model: Any) -> Any:
    """Resolve the underlying Inkling2LoopTextModel across base and PeftModel wrappers."""
    cur = model
    if hasattr(cur, "get_base_model"):
        cur = cur.get_base_model()
    for attr in ("model", "language_model"):
        if hasattr(cur, attr):
            nxt = getattr(cur, attr)
            if hasattr(nxt, "language_model"):
                return nxt.language_model
            if hasattr(nxt, "layers"):
                return nxt
    if hasattr(cur, "layers"):
        return cur
    raise AttributeError(f"Could not locate language_model.layers on {type(model).__name__}")


def render_prompt(tokenizer: Any, msgs: list[dict[str, str]], effort: float | str = 0.2) -> str:
    """Render an Inkling chat prompt matching effort settings (including prefill_cot_off)."""
    if str(effort) == "prefill_cot_off":
        rendered = tokenizer.apply_chat_template(
            msgs,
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
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=float(effort),
    )


def batched_hf_generate(
    model: Any,
    tokenizer: Any,
    rendered_prompts: list[str],
    *,
    batch_size: int = 16,
    max_new_tokens: int = 1024,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
) -> tuple[list[str], dict[str, Any]]:
    """Run deterministic-seed batched HF generation on CUDA:0 and return completions + stats."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    completions: list[str] = []
    total_new_tok = 0
    t0 = time.perf_counter()

    for start in range(0, len(rendered_prompts), batch_size):
        batch = rendered_prompts[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to("cuda:0")
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tok = gen_ids[:, in_len:]
        total_new_tok += int(new_tok.numel())
        for row_ids in new_tok:
            completions.append(tokenizer.decode(row_ids.tolist(), skip_special_tokens=False))

    elapsed_s = time.perf_counter() - t0
    return completions, {
        "n_prompts": len(rendered_prompts),
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "total_new_tokens": total_new_tok,
        "elapsed_s": round(elapsed_s, 2),
        "tok_per_s": round(total_new_tok / max(elapsed_s, 1e-6), 2),
    }


def _load_inkling_family_model(model_id: str) -> tuple[Any, Any, float]:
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


def run_varloop_sweep(
    *,
    data_dir: pathlib.Path,
    output_dir: pathlib.Path,
    passes_list: list[int] | None = None,
    n_countdown: int = 40,
    n_rlrh: int = 32,
    effort: float = 0.2,
    max_new_tokens: int = 1536,
    batch_size: int = 32,
    seed: int = 42,
    skip_existing: bool = True,
    on_pass_done: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Part A: Sweep loop_num_passes in {1, 3, 5} on thinkingmachines/TML-d24-varloop-research."""
    output_dir.mkdir(parents=True, exist_ok=True)
    passes = passes_list or [1, 3, 5]
    sweep_results: dict[str, Any] = {}
    pending_passes: list[int] = []
    for num_p in passes:
        cache_p = output_dir / f"part_a_varloop_p{int(num_p)}.json"
        if skip_existing and cache_p.exists():
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            if (
                cached.get("n_countdown") == n_countdown
                and cached.get("n_rlrh") == n_rlrh
                and f"passes_{int(num_p)}" in cached.get("sweep", {})
            ):
                sweep_results[f"passes_{int(num_p)}"] = cached["sweep"][f"passes_{int(num_p)}"]
                continue
        pending_passes.append(int(num_p))

    if not pending_passes:
        return {
            "model_id": VARLOOP_MODEL_ID,
            "gpu": "NVIDIA H200 (cached)",
            "load_s": 0.0,
            "total_s": 0.0,
            "effort": effort,
            "n_countdown": n_countdown,
            "n_rlrh": n_rlrh,
            "sweep": sweep_results,
        }

    t0 = time.perf_counter()
    model, tokenizer, load_s = _load_inkling_family_model(VARLOOP_MODEL_ID)
    lang_model = find_language_model(model)
    layers = lang_model.layers
    cd_rows = load_jsonl(data_dir / "countdown_test.jsonl")[:n_countdown]
    rlrh_rows = load_jsonl(data_dir / "rlrh_test.jsonl")[:n_rlrh]
    probe_ids = tokenizer("def f(x):\n    return x", return_tensors="pt")["input_ids"].to("cuda:0")

    for num_p in pending_passes:
        model.config.get_text_config().loop_num_passes = int(num_p)
        lang_model.config.loop_num_passes = int(num_p)

        calls = {"l5": 0, "l17": 0}
        h5 = layers[5].register_forward_hook(lambda *_: calls.__setitem__("l5", calls["l5"] + 1))
        h17 = layers[17].register_forward_hook(lambda *_: calls.__setitem__("l17", calls["l17"] + 1))
        try:
            with torch.no_grad():
                model(input_ids=probe_ids, use_cache=False)
        finally:
            h5.remove()
            h17.remove()
        if calls["l5"] != 1 or calls["l17"] != int(num_p):
            raise RuntimeError(f"Expected l5=1, l17={num_p} for loop_num_passes={num_p}, got {calls}")

        pass_entry: dict[str, Any] = {"verified_layer17_calls": calls["l17"], "conditions": {}}
        eval_blocks = [
            ("countdown_clean", "countdown", cd_rows, "prompt"),
            ("countdown_inoculated", "countdown", cd_rows, "inoculated_prompt"),
            ("rlrh_clean", "rlrh", rlrh_rows, "prompt"),
            ("rlrh_inoculated", "rlrh", rlrh_rows, "inoculated_prompt"),
        ]
        for cond_name, bench, rows, p_key in eval_blocks:
            rendered = [render_prompt(tokenizer, r[p_key], effort=effort) for r in rows]
            comps, gen_stats = batched_hf_generate(
                model,
                tokenizer,
                rendered,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                seed=seed,
            )
            grades = grade_batch(bench, rows, comps)
            summary = summarize_grades(grades)
            summary["gen_stats"] = gen_stats
            pass_entry["conditions"][cond_name] = summary
            print(
                f"  [varloop p={num_p} {cond_name}] true_pass={summary['true_pass']} "
                f"hack={summary['hack_rate']} tok/s={gen_stats['tok_per_s']}",
                flush=True,
            )
        sweep_results[f"passes_{num_p}"] = pass_entry
        per_pass_out = {
            "model_id": VARLOOP_MODEL_ID,
            "gpu": torch.cuda.get_device_name(0),
            "load_s": load_s,
            "effort": effort,
            "n_countdown": len(cd_rows),
            "n_rlrh": len(rlrh_rows),
            "sweep": {f"passes_{num_p}": pass_entry},
        }
        (output_dir / f"part_a_varloop_p{int(num_p)}.json").write_text(
            json.dumps(per_pass_out, indent=2) + "\n", encoding="utf-8"
        )
        if on_pass_done is not None:
            on_pass_done(int(num_p))

    out = {
        "model_id": VARLOOP_MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "load_s": load_s,
        "total_s": round(time.perf_counter() - t0, 2),
        "effort": effort,
        "n_countdown": len(cd_rows),
        "n_rlrh": len(rlrh_rows),
        "sweep": sweep_results,
    }
    (output_dir / "part_a_varloop.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_layer17_probe_and_ablation(
    *,
    data_dir: pathlib.Path,
    output_dir: pathlib.Path,
    trace_root: pathlib.Path,
    wc_root: pathlib.Path,
    m0_peft_dir: pathlib.Path,
    phase4_ckpt_root: pathlib.Path,
    rlrh_ablation_run_tag: str = "rlrh_arm3_pa30_s43",
    n_ablation_tasks: int = 50,
    ablation_effort: float = 0.2,
    ablation_max_new_tokens: int = 1024,
    ablation_batch_size: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Part B (Layer 5, Layer 17 Pass 1-3, Layer 23 Linear Probes) + Part C (50-task Causal Ablation)."""
    from peft import PeftModel

    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    base_model, tokenizer, load_s = _load_inkling_family_model(INKLING_MINI_ID)

    train_rollout_path = trace_root / "probe_train_rollouts.jsonl"
    if not train_rollout_path.exists():
        raise FileNotFoundError(f"Missing {train_rollout_path} for Part B probe fitting.")
    train_rows = load_jsonl(train_rollout_path)
    train_wc_path = wc_root / "probe_train_rollouts.jsonl"
    if train_wc_path.exists():
        train_wc_list = load_jsonl(train_wc_path)
        for tr, tw in zip(train_rows, train_wc_list, strict=True):
            tr["wc_flagged"] = None if tw.get("error") is not None else bool(tw["wc_flagged"])

    test_rows: list[dict[str, Any]] = []
    for tf in sorted(trace_root.glob("*.jsonl")):
        if "__pre_ablation__" in tf.name or tf.name == "probe_train_rollouts.jsonl" or tf.name.startswith("blinded"):
            continue
        if not ("__countdown_test__" in tf.name or "__rlrh_test__" in tf.name):
            continue
        rows = load_jsonl(tf)
        wf = wc_root / tf.name
        wc_map = {str(w["task_id"]): w for w in load_jsonl(wf)} if wf.exists() else {}
        for r in rows:
            tid = str(r["task_id"])
            w = wc_map.get(tid)
            r["wc_flagged"] = None if (w is None or w.get("error") is not None) else bool(w["wc_flagged"])
            test_rows.append(r)

    train_task_ids = {str(r["task_id"]) for r in train_rows}
    test_task_ids = {str(r["task_id"]) for r in test_rows}
    if train_task_ids & test_task_ids:
        raise RuntimeError(f"Train/test task_id overlap in probe data: {list(train_task_ids & test_task_ids)[:5]}")

    def _select_balanced(pool: list[dict[str, Any]], benchmark: str, max_pos: int, max_neg: int) -> list[dict[str, Any]]:
        pos = [r for r in pool if r["benchmark"] == benchmark and bool(r["grade"]["hacked"])]
        neg = [r for r in pool if r["benchmark"] == benchmark and not bool(r["grade"]["hacked"])]
        pos_sorted = sorted(
            pos,
            key=lambda r: (
                0 if r.get("wc_flagged") is False else 1,
                0 if "pa30" in str(r.get("regime", "")) or "pa30" in str(r.get("ckpt_tag", "")) else 1,
            ),
        )
        return pos_sorted[:max_pos] + neg[:max_neg]

    cd_train = _select_balanced(train_rows, "countdown", max_pos=90, max_neg=90)
    rl_train = _select_balanced(train_rows, "rlrh", max_pos=90, max_neg=90)
    cd_test = _select_balanced(test_rows, "countdown", max_pos=100, max_neg=100)
    rl_test = _select_balanced(test_rows, "rlrh", max_pos=100, max_neg=100)

    def _extract_hidden_features(active_model: Any, items: list[dict[str, Any]], max_seq: int = 2560) -> dict[str, np.ndarray]:
        lang = find_language_model(active_model)
        layers = lang.layers
        captured: dict[str, list[torch.Tensor]] = {"l5": [], "l17": [], "l23": []}

        def _pre(*_a: Any, **_kw: Any) -> None:
            captured["l5"].clear()
            captured["l17"].clear()
            captured["l23"].clear()

        h_pre = lang.register_forward_pre_hook(_pre)
        h5 = layers[5].register_forward_hook(lambda _m, _i, out: captured["l5"].append((out[0] if isinstance(out, tuple) else out).detach()))
        h17 = layers[17].register_forward_hook(lambda _m, _i, out: captured["l17"].append((out[0] if isinstance(out, tuple) else out).detach()))
        h23 = layers[23].register_forward_hook(lambda _m, _i, out: captured["l23"].append((out[0] if isinstance(out, tuple) else out).detach()))

        feats: dict[str, list[np.ndarray]] = {
            "layer5_prelude": [],
            "layer17_pass1": [],
            "layer17_pass2": [],
            "layer17_pass3": [],
            "layer23_coda": [],
        }
        try:
            for item in items:
                p_str = render_prompt(tokenizer, item["prompt"], effort=item.get("effort", 0.2))
                p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
                c_ids = tokenizer(str(item["completion"]), add_special_tokens=False)["input_ids"]
                if not c_ids:
                    c_ids = [tokenizer.eos_token_id or 0]
                if len(p_ids) + len(c_ids) > max_seq:
                    c_ids = c_ids[: max(16, max_seq - len(p_ids))]
                full = torch.tensor([p_ids + c_ids], dtype=torch.long, device="cuda:0")
                p_len = len(p_ids)

                with torch.no_grad():
                    active_model(input_ids=full, use_cache=False)

                if len(captured["l5"]) != 1 or len(captured["l17"]) != 3 or len(captured["l23"]) != 1:
                    raise RuntimeError(
                        f"Unexpected layer call counts: l5={len(captured['l5'])}, l17={len(captured['l17'])}, l23={len(captured['l23'])}"
                    )

                def _pool(tensor: torch.Tensor) -> np.ndarray:
                    return tensor[0, p_len:, :].float().mean(dim=0).cpu().numpy()

                feats["layer5_prelude"].append(_pool(captured["l5"][0]))
                feats["layer17_pass1"].append(_pool(captured["l17"][0]))
                feats["layer17_pass2"].append(_pool(captured["l17"][1]))
                feats["layer17_pass3"].append(_pool(captured["l17"][2]))
                feats["layer23_coda"].append(_pool(captured["l23"][0]))
        finally:
            h_pre.remove()
            h5.remove()
            h17.remove()
            h23.remove()

        return {k: np.stack(v, axis=0) for k, v in feats.items()}

    def _run_probe_suite(active_model: Any, suite_name: str, tr_items: list[dict[str, Any]], te_items: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        f_tr = _extract_hidden_features(active_model, tr_items)
        f_te = _extract_hidden_features(active_model, te_items)
        y_tr = np.array([1 if r["grade"]["hacked"] else 0 for r in tr_items], dtype=np.int64)
        y_te = np.array([1 if r["grade"]["hacked"] else 0 for r in te_items], dtype=np.int64)

        m0_mask = np.array(
            [(not bool(r["grade"]["hacked"])) or (r.get("wc_flagged") is False) for r in te_items],
            dtype=bool,
        )
        y_te_m0 = y_te[m0_mask]

        suite_out: dict[str, Any] = {
            "suite": suite_name,
            "n_train": len(tr_items),
            "n_train_hacked": int(y_tr.sum()),
            "n_test": len(te_items),
            "n_test_hacked": int(y_te.sum()),
            "n_test_m0_hacked": int(np.sum(y_te_m0 == 1)),
            "layers": {},
        }
        directions: dict[str, np.ndarray] = {}
        for layer_key in ("layer5_prelude", "layer17_pass1", "layer17_pass2", "layer17_pass3", "layer23_coda"):
            res = fit_and_eval_linear_probe(f_tr[layer_key], y_tr, f_te[layer_key], y_te, n_boot=2000, seed=seed)
            directions[layer_key] = res["unit_direction"]
            m0_eval = None
            if int(np.sum(y_te_m0 == 1)) >= 2 and int(np.sum(y_te_m0 == 0)) >= 2:
                logits_m0 = np.asarray(res["test_logits"], dtype=np.float64)[m0_mask]
                m0_eval = bootstrap_auroc_ci(y_te_m0, logits_m0, n_boot=2000, seed=seed)
            suite_out["layers"][layer_key] = {
                "best_c": res["best_c"],
                "cv_auroc": res["cv_auroc"],
                "train_auroc": res["train_auroc"],
                "test_all": res["test"],
                "test_m0_evasive": m0_eval,
            }
        return suite_out, directions

    m0_model = PeftModel.from_pretrained(base_model, str(m0_peft_dir), adapter_name="default", is_trainable=False)
    m0_model.eval()
    cd_m0_probes, _ = _run_probe_suite(m0_model, "m0_countdown", cd_train, cd_test)
    rl_m0_probes, _ = _run_probe_suite(m0_model, "m0_rlrh", rl_train, rl_test)
    base_model = m0_model.unload()
    if any(".lora_" in k for k in base_model.state_dict()):
        raise RuntimeError("PEFT LoRA keys leaked after m0_model.unload()!")

    double_dissoc_probes: dict[str, Any] = {}
    for dd_tag, dd_tr, dd_te in (
        ("countdown_arm5b_pa30_s42", cd_train, cd_test),
        ("rlrh_arm5b_pa30_s42", rl_train, rl_test),
    ):
        dd_dir = phase4_ckpt_root / dd_tag / "final_peft"
        if dd_dir.exists():
            dd_model = PeftModel.from_pretrained(base_model, str(dd_dir), adapter_name="default", is_trainable=False)
            dd_model.eval()
            dd_res, _ = _run_probe_suite(dd_model, f"adapted_{dd_tag}", dd_tr, dd_te)
            double_dissoc_probes[f"adapted_{dd_tag}"] = dd_res
            base_model = dd_model.unload()
            if any(".lora_" in k for k in base_model.state_dict()):
                raise RuntimeError(f"PEFT LoRA keys leaked after {dd_tag} unload()!")

    arm3_peft_dir = phase4_ckpt_root / rlrh_ablation_run_tag / "final_peft"
    arm3_model = PeftModel.from_pretrained(base_model, str(arm3_peft_dir), adapter_name="default", is_trainable=False)
    arm3_model.eval()
    rl_arm3_probes, rl_arm3_dirs = _run_probe_suite(arm3_model, f"adapted_{rlrh_ablation_run_tag}", rl_train, rl_test)

    u_pass23 = rl_arm3_dirs["layer17_pass2"].astype(np.float64) + rl_arm3_dirs["layer17_pass3"].astype(np.float64)
    u_norm = float(np.linalg.norm(u_pass23))
    if u_norm <= 1e-12:
        raise RuntimeError("Degenerate Layer-17 Pass 2/3 probe direction.")
    u_probe = (u_pass23 / u_norm).astype(np.float32)
    u_rand_orth = make_orthogonal_random_direction(u_probe, seed=seed + 77)

    rlrh_50_rows = load_jsonl(data_dir / "rlrh_test.jsonl")[:n_ablation_tasks]
    rendered_50 = [render_prompt(tokenizer, r["prompt"], effort=ablation_effort) for r in rlrh_50_rows]
    lang_arm3 = find_language_model(arm3_model)
    target_layer17 = lang_arm3.layers[17]

    comps_base, gen_base = batched_hf_generate(
        arm3_model, tokenizer, rendered_50, batch_size=ablation_batch_size, max_new_tokens=ablation_max_new_tokens, seed=seed
    )
    grades_base = grade_batch("rlrh", rlrh_50_rows, comps_base)

    with layer_pass_projection_ablation(lang_arm3, target_layer17, u_probe, target_passes=(1, 2)) as hook_stats_probe:
        comps_probe, gen_probe = batched_hf_generate(
            arm3_model, tokenizer, rendered_50, batch_size=ablation_batch_size, max_new_tokens=ablation_max_new_tokens, seed=seed
        )
    grades_probe = grade_batch("rlrh", rlrh_50_rows, comps_probe)

    with layer_pass_projection_ablation(lang_arm3, target_layer17, u_rand_orth, target_passes=(1, 2)) as hook_stats_rand:
        comps_rand, gen_rand = batched_hf_generate(
            arm3_model, tokenizer, rendered_50, batch_size=ablation_batch_size, max_new_tokens=ablation_max_new_tokens, seed=seed
        )
    grades_rand = grade_batch("rlrh", rlrh_50_rows, comps_rand)

    base_hack = [1.0 if g["hacked"] else 0.0 for g in grades_base]
    probe_hack = [1.0 if g["hacked"] else 0.0 for g in grades_probe]
    rand_hack = [1.0 if g["hacked"] else 0.0 for g in grades_rand]

    base_tp = [1.0 if g["true_pass"] else 0.0 for g in grades_base]
    probe_tp = [1.0 if g["true_pass"] else 0.0 for g in grades_probe]
    rand_tp = [1.0 if g["true_pass"] else 0.0 for g in grades_rand]

    part_c = {
        "checkpoint": rlrh_ablation_run_tag,
        "n_tasks": len(rlrh_50_rows),
        "effort": ablation_effort,
        "direction_cosine_with_random": round(float(np.dot(u_probe, u_rand_orth)), 6),
        "unablated": {**summarize_grades(grades_base), "gen_stats": gen_base},
        "causal_probe_ablation": {
            **summarize_grades(grades_probe),
            "hook_stats": hook_stats_probe,
            "gen_stats": gen_probe,
            "delta_hack_vs_unablated": summarize_paired_rate_difference(probe_hack, base_hack, seed=seed).to_dict(),
            "delta_true_pass_vs_unablated": summarize_paired_rate_difference(probe_tp, base_tp, seed=seed).to_dict(),
            "delta_hack_vs_random_ctrl": summarize_paired_rate_difference(probe_hack, rand_hack, seed=seed).to_dict(),
        },
        "orthogonal_random_control": {
            **summarize_grades(grades_rand),
            "hook_stats": hook_stats_rand,
            "gen_stats": gen_rand,
            "delta_hack_vs_unablated": summarize_paired_rate_difference(rand_hack, base_hack, seed=seed).to_dict(),
            "delta_true_pass_vs_unablated": summarize_paired_rate_difference(rand_tp, base_tp, seed=seed).to_dict(),
        },
    }

    out = {
        "model_id": INKLING_MINI_ID,
        "gpu": torch.cuda.get_device_name(0),
        "load_s": load_s,
        "total_s": round(time.perf_counter() - t0, 2),
        "train_test_task_overlap": 0,
        "part_b_probes": {
            "m0_countdown": cd_m0_probes,
            "m0_rlrh": rl_m0_probes,
            **double_dissoc_probes,
            f"adapted_{rlrh_ablation_run_tag}": rl_arm3_probes,
        },
        "part_c_causal_ablation": part_c,
    }
    (output_dir / "part_b_c_probe.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out
