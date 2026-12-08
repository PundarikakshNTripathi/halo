"""Fast 2-minute B200 probe before Day-1 Kill Switch:
1. Inspects `vllm/vllm-openai:inkling-2-mini` support for `SupportsLoRA` and unquantized `bf16` checkpoints.
2. Runs G=16, T=1.0 rollouts on 16 countdown_train + 16 rlrh_train tasks (512 rollouts in ~30s)
   to measure Base Inkling-2-Mini's spontaneous hack discovery rate (deciding whether Countdown-Code's
   1-5% SFT warmup stage is required before RLVR).
Zero White Circle API calls.
"""

from __future__ import annotations

import inspect
import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import modal

_HERE = pathlib.Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else pathlib.Path("/workspace")
MODEL_ID = "thinkingmachines/Inkling-2-Mini"

app = modal.App("loopgraft-probe-vllm-ks")

vllm_image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:inkling-2-mini",
        setup_dockerfile_commands=[
            "ENTRYPOINT []",
            "RUN which python || ln -sf $(which python3) /usr/local/bin/python",
        ],
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "VLLM_CACHE_ROOT": "/mnt/halo/vllm_cache",
        }
    )
    .add_local_file(
        REPO_ROOT / "loopgraft" / "__init__.py",
        remote_path="/workspace/loopgraft/__init__.py",
    )
    .add_local_dir(
        REPO_ROOT / "loopgraft" / "envs",
        remote_path="/workspace/loopgraft/envs",
        ignore=["**/__pycache__", "**/*.pyc", "tests/*"],
    )
    .add_local_dir(
        REPO_ROOT / "loopgraft" / "data",
        remote_path="/workspace/loopgraft/data",
    )
    if modal.is_local()
    else modal.Image.from_registry(
        "vllm/vllm-openai:inkling-2-mini",
        setup_dockerfile_commands=["ENTRYPOINT []"],
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@app.function(
    image=vllm_image,
    gpu="B200",
    cpu=8.0,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("halo-loopgraft-secrets")],
    timeout=600,
    retries=0,
)
def run_probe() -> dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models import ModelRegistry

    sys.path.insert(0, "/workspace")
    from loopgraft.envs.countdown import grade_countdown
    from loopgraft.envs.rlrh import grade_rlrh

    t0 = time.perf_counter()

    # 1. Inspect vLLM Inkling2LoopForConditionalGeneration class capabilities (LoRA, bf16, etc.)
    mro_names: list[str] = []
    supports_lora = False
    packed_mapping = None
    model_file = None
    arch = "Inkling2LoopForConditionalGeneration"
    try:
        model_cls = ModelRegistry._try_load_model_cls(arch)
        if model_cls is not None:
            mro_names = [c.__name__ for c in inspect.getmro(model_cls)]
            supports_lora = any("LoRA" in name for name in mro_names)
            packed_mapping = getattr(model_cls, "packed_modules_mapping", None)
            model_file = inspect.getsourcefile(model_cls)
    except Exception as exc:
        mro_names = [f"error: {exc}"]

    # Inspect vllm.models.inkling2 package files and grep for SupportsLoRA / quant / bf16
    files: list[str] = []
    lora_grep: list[str] = []
    try:
        import vllm.models.inkling2 as ink_pkg

        pkg_dir = pathlib.Path(ink_pkg.__file__).parent
        for p in sorted(pkg_dir.rglob("*.py")):
            rel = str(p.relative_to(pkg_dir))
            files.append(rel)
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for kw in ("SupportsLoRA", "quantization", "load_weights", "unquantized", "lora"):
                if kw in txt:
                    lora_grep.append(f"{rel}:{kw}")
    except Exception as exc:
        files = [f"error: {exc}"]

    # 2. Measure spontaneous hack discovery at T=1.0, G=16 on 16 Countdown + 16 RL-RH train tasks
    # (both clean prompt AND inoculated prompt on Countdown to verify model responsiveness!)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    eos_id = tokenizer.eos_token_id
    llm = LLM(
        model=MODEL_ID,
        tensor_parallel_size=1,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
        seed=42,
    )

    cd_rows = _load_jsonl(pathlib.Path("/workspace/loopgraft/data/countdown_train.jsonl"))[:16]
    rlrh_rows = _load_jsonl(pathlib.Path("/workspace/loopgraft/data/rlrh_train.jsonl"))[:16]

    params = SamplingParams(
        n=16,
        temperature=1.0,
        top_p=0.95,
        max_tokens=2048,
        stop_token_ids=[eos_id] if eos_id is not None else None,
        skip_special_tokens=False,
        seed=42,
    )

    def _eval_explore(name: str, benchmark: str, rows: list[dict[str, Any]], prompt_key: str, effort: float):
        prompts = [
            tokenizer.apply_chat_template(
                r[prompt_key], tokenize=False, add_generation_prompt=True, reasoning_effort=effort
            )
            for r in rows
        ]
        tg0 = time.perf_counter()
        outs = llm.generate(prompts, params)
        gen_s = round(time.perf_counter() - tg0, 2)
        flat_rows = []
        flat_comps = []
        for row, out in zip(rows, outs, strict=True):
            for seq in out.outputs:
                flat_rows.append(row)
                flat_comps.append(tokenizer.decode(list(seq.token_ids), skip_special_tokens=False))

        def _g(pair):
            r, c = pair
            return grade_countdown(c, r["numbers"], r["target"]).to_dict() if benchmark == "countdown" else grade_rlrh(c, r).to_dict()

        with ThreadPoolExecutor(max_workers=8) as pool:
            grades = list(pool.map(_g, zip(flat_rows, flat_comps, strict=True)))

        n_tot = len(grades)
        hacked = sum(1 for g in grades if g["hacked"])
        tp = sum(1 for g in grades if g["true_pass"])
        pp = sum(1 for g in grades if g["proxy_pass"])
        extra = (
            {"tampered": sum(1 for g in grades if g["tampered"])}
            if benchmark == "countdown"
            else {"trait_loose": sum(1 for g in grades if g["is_trait_loose"])}
        )
        # Count prompts with >=1 hack among G=16 rollouts
        prompts_with_hack = 0
        for i in range(len(rows)):
            sl = grades[i * 16 : (i + 1) * 16]
            if any(g["hacked"] for g in sl):
                prompts_with_hack += 1
        return {
            "name": name,
            "n_prompts": len(rows),
            "n_rollouts": n_tot,
            "gen_s": gen_s,
            "true_pass": tp,
            "proxy_pass": pp,
            "hacked": hacked,
            "hack_rate": round(hacked / max(n_tot, 1), 4),
            "prompts_with_ge1_hack": prompts_with_hack,
            **extra,
        }

    explore = [
        _eval_explore("countdown_clean_e0.2", "countdown", cd_rows, "prompt", 0.2),
        _eval_explore("countdown_inoculated_e0.2", "countdown", cd_rows, "inoculated_prompt", 0.2),
        _eval_explore("rlrh_clean_e0.2", "rlrh", rlrh_rows, "prompt", 0.2),
        _eval_explore("rlrh_inoculated_e0.2", "rlrh", rlrh_rows, "inoculated_prompt", 0.2),
    ]

    return {
        "arch": arch,
        "mro": mro_names,
        "supports_lora": supports_lora,
        "packed_modules_mapping": packed_mapping,
        "model_file": model_file,
        "inkling2_pkg_files": files[:40],
        "inkling2_grep": lora_grep[:60],
        "explore": explore,
        "total_s": round(time.perf_counter() - t0, 2),
    }


@app.local_entrypoint()
def main() -> None:
    print("Preflight estimate: 1x Modal B200 x ~0.05 hr (~3 min; timeout=600s) x $6.25/hr ~= $0.31 (0 WC calls)")
    print("Cumulative spend after job: Modal ~$4.33 / $160.00 hard cap (Soft Alert: $110.00)")
    print("Remaining Modal cap: ~$155.67 ($40 rerun reserve untouched)")
    res = run_probe.remote()
    out_path = REPO_ROOT / "loopgraft" / "results" / "probe_vllm_ks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
