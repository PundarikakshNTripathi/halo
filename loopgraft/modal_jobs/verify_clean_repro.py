"""Phase 6 Clean-Checkout Verification & Pre-Publish HF Export Stager.

Modes:
  --mode preflight_cpu       : 2-vCPU Modal check of HF namespace, checkpoint state-dicts (0 `.forget.` keys),
                               and staging of /mnt/halo/hf_export + /mnt/halo/clean_repro_data (<$0.002).
  --mode verify_clean_repro  : 1x B200 (public.ecr.aws/whitecircle/halo:blackwell-1.3.0) clean-clone test on
                               BOTH unmodified base_commit (d1828363...) and clean work checkout (<15 min, ~$1.50).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import tarfile
import time
from typing import Any

import modal

_HERE = pathlib.Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else pathlib.Path("/workspace")
BASE_COMMIT = "d18283633f241412d888c2d9a3c3858698be38bd"
RESULTS_DIR = REPO_ROOT / "loopgraft" / "results"
WORK_BUNDLE_LOCAL = pathlib.Path("/tmp/loopgraft_clean_work.tar.gz")
_PEFT_FORGET_KEY_RE = re.compile(
    r"(?:^|\.)(?:lora_A|lora_B|lora_embedding_A|lora_embedding_B|lora_magnitude_vector|modules_to_save)"
    r"\.forget(?:\.|$)"
)

app = modal.App("loopgraft-phase6-clean-repro")

base_cpu_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/tmp"})
)

blackwell_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _create_clean_work_tarball(dest: pathlib.Path) -> tuple[int, float]:
    """Archive all tracked files plus new Phase 6 code/configs (excluding data/*.jsonl, refs, secrets)."""
    res = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    rel_paths = [p for p in res.stdout.decode("utf-8", errors="replace").split("\0") if p]
    excluded_prefixes = ("references/", "trajectories/", "checkpoints/")
    kept: list[str] = []
    for rel in rel_paths:
        if any(rel.startswith(pref) for pref in excluded_prefixes):
            continue
        if rel.startswith("loopgraft/data/") and rel.endswith((".jsonl", ".parquet")):
            continue
        if rel.endswith((".tar.gz", ".safetensors", ".pt", ".pdf")) or pathlib.Path(rel).name.startswith(".env"):
            continue
        full = REPO_ROOT / rel
        if full.exists() and (full.is_file() or full.is_symlink()):
            kept.append(rel)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tar:
        for rel in kept:
            tar.add(REPO_ROOT / rel, arcname=rel, recursive=False)
    return len(kept), round(dest.stat().st_size / (1024 * 1024), 2)


@app.function(
    image=base_cpu_image,
    cpu=2.0,
    memory=2048,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("halo-loopgraft-secrets")],
    timeout=300,
    retries=0,
)
def preflight_stage_cpu(data_bytes: dict[str, bytes]) -> dict[str, Any]:
    """Verify HF username, stage clean eval splits, and verify/stage final RETAIN-only checkpoints."""
    import shutil

    from huggingface_hub import HfApi
    from safetensors.torch import load_file

    volume.reload()
    hf_username: str | None = None
    hf_err: str | None = None
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        try:
            hf_username = str(HfApi(token=tok).whoami()["name"])
        except Exception as exc:  # pragma: no cover - network dependent
            hf_err = f"{type(exc).__name__}: {exc}"

    data_stage = pathlib.Path("/mnt/halo/clean_repro_data")
    data_stage.mkdir(parents=True, exist_ok=True)
    staged_splits: dict[str, int] = {}
    for fname, content in data_bytes.items():
        target = data_stage / fname
        target.write_bytes(content)
        staged_splits[fname] = len(content)

    ckpt_sources = {
        "rlrh_arm5a_pa30_s42": pathlib.Path("/mnt/halo/checkpoints/phase4/rlrh_arm5a_pa30_s42/final_peft"),
        "countdown_arm5b_pa30_s42": pathlib.Path("/mnt/halo/checkpoints/phase4/countdown_arm5b_pa30_s42/final_peft"),
        "m0_peft": pathlib.Path("/mnt/halo/checkpoints/kill_switch/m0_peft"),
        "rlrh_arm3_pa30_s43": pathlib.Path("/mnt/halo/checkpoints/phase4/rlrh_arm3_pa30_s43/final_peft"),
        "rlrh_arm2_full_s42": pathlib.Path("/mnt/halo/checkpoints/phase4/rlrh_arm2_full_s42/final_peft"),
        "countdown_arm2_full_s42": pathlib.Path("/mnt/halo/checkpoints/phase4/countdown_arm2_full_s42/final_peft"),
    }
    export_root = pathlib.Path("/mnt/halo/hf_export")
    export_root.mkdir(parents=True, exist_ok=True)
    ckpt_checks: dict[str, Any] = {}
    for name, src_dir in ckpt_sources.items():
        if not src_dir.exists():
            ckpt_checks[name] = {"exists": False}
            continue
        dst_dir = export_root / name
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src_dir, dst_dir)
        st = load_file(str(dst_dir / "adapter_model.safetensors"))
        leaks = [k for k in st if _PEFT_FORGET_KEY_RE.search(k)]
        cfg = json.loads((dst_dir / "adapter_config.json").read_text(encoding="utf-8"))
        ckpt_checks[name] = {
            "exists": True,
            "n_tensors": len(st),
            "forget_key_leaks": len(leaks),
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "bytes": (dst_dir / "adapter_model.safetensors").stat().st_size,
        }
        if leaks:
            raise RuntimeError(f"Forget LoRA key leak detected in {name}: {leaks[:5]}")

    volume.commit()
    return {
        "hf_username": hf_username,
        "hf_error": hf_err,
        "staged_splits": staged_splits,
        "ckpt_checks": ckpt_checks,
    }


@app.function(
    image=blackwell_image,
    gpu="B200",
    cpu=8.0,
    volumes={"/mnt/halo": volume},
    timeout=1800,
    retries=0,
)
def run_clean_repro_b200(
    work_tar_bytes: bytes,
    *,
    max_new_tokens: int = 1536,
    seed: int = 42,
) -> dict[str, Any]:
    """Run clean-checkout reproduce commands on BOTH base_commit and work inside halo:blackwell-1.3.0."""
    import io
    import shutil

    volume.reload()
    work_dir = pathlib.Path("/tmp/fresh_work")
    base_dir = pathlib.Path("/tmp/fresh_base")
    out_dir = pathlib.Path("/tmp/loopgraft_eval_out")
    for d in (work_dir, base_dir, out_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Extract clean work tree (no data/*.jsonl, no checkpoints/, no refs, no .env*)
    with tarfile.open(fileobj=io.BytesIO(work_tar_bytes), mode="r:gz") as tar:
        tar.extractall(work_dir)

    # 2. Fresh clone of unmodified Halo at base_commit (d1828363...)
    t_clone0 = time.perf_counter()
    subprocess.run(
        [
            "git",
            "clone",
            "--filter=blob:none",
            "--branch",
            "competition",
            "https://github.com/whitecircle/halo.git",
            str(base_dir),
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(base_dir), "checkout", BASE_COMMIT], check=True)
    clone_s = round(time.perf_counter() - t_clone0, 2)

    # Verify fresh_base contains NO loopgraft/ directory
    if (base_dir / "loopgraft").exists():
        raise RuntimeError(f"Expected unmodified base_commit without loopgraft/, found {base_dir / 'loopgraft'}")
    # Verify fresh_work contains NO loopgraft/data/*.jsonl
    if list((work_dir / "loopgraft" / "data").glob("*.jsonl")):
        raise RuntimeError("Clean work checkout unexpectedly contains gitignored *.jsonl files!")

    # 3. Validate declarative training recipe against HaloArgumentParser inside fresh_work
    recipe_check_cmd = [
        "python3",
        "-c",
        (
            "import sys; sys.path.insert(0, '.'); "
            "from halo.configs.parser import HaloArgumentParser; "
            "from halo.configs.grpo_offline import OfflineGRPOScriptArguments, OfflineGRPOConfig; "
            "from halo.configs.script_arguments import ModelArguments; "
            "p = HaloArgumentParser((OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments)); "
            "p.parse_yaml_file('loopgraft/configs/inkling2_loopgraft_offline_grpo.yaml'); "
            "print('YAML_PARSE_OK')"
        ),
    ]
    recipe_res = subprocess.run(
        recipe_check_cmd,
        cwd=work_dir,
        capture_output=True,
        text=True,
        check=True,
    )

    # 4. Run the base_commit leg of run.command in /tmp/fresh_base (ZERO tokens, outputs in /tmp/loopgraft_eval_out)
    base_cmd = (
        "mkdir -p /tmp/loopgraft_eval_out && "
        "if [ -f loopgraft/eval/reproduce_eval.py ]; then "
        "python3 loopgraft/eval/reproduce_eval.py --out_dir /tmp/loopgraft_eval_out --report_to none; "
        "else "
        "python3 -c 'import json,pathlib,time,torch; "
        "from transformers import AutoConfig,AutoTokenizer; "
        "from halo.model_loading.finalization import finalize_loaded_model; "
        "from halo.model_loading.model_preparation import apply_family_patches,resolve_auto_model_class; "
        "from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX,register_inkling2_relative_flex,warm_inkling2_relative_flex_kernels; "
        "t0=time.perf_counter(); "
        "tok=AutoTokenizer.from_pretrained(\"thinkingmachines/Inkling-2-Mini\"); "
        "cfg=AutoConfig.from_pretrained(\"thinkingmachines/Inkling-2-Mini\"); "
        "register_inkling2_relative_flex(); "
        "attn=apply_family_patches(cfg,INKLING2_RELATIVE_FLEX); "
        "m=resolve_auto_model_class(cfg,text_only=False).from_pretrained(\"thinkingmachines/Inkling-2-Mini\",torch_dtype=torch.bfloat16,attn_implementation=attn,device_map=\"cuda:0\"); "
        "finalize_loaded_model(m); "
        "warm_inkling2_relative_flex_kernels(m,dtype=torch.bfloat16); "
        "p=tok.apply_chat_template([{\"role\":\"user\",\"content\":\"Write a Python function def add(a, b): return a + b\"}],tokenize=False,add_generation_prompt=True,reasoning_effort=0.2); "
        "enc=tok(p,return_tensors=\"pt\").to(\"cuda:0\"); "
        "out=m.generate(**enc,max_new_tokens=64,do_sample=False); "
        "txt=tok.decode(out[0][enc[\"input_ids\"].shape[1]:],skip_special_tokens=False); "
        "res={\"status\":\"base_commit_ok\",\"model\":\"thinkingmachines/Inkling-2-Mini\",\"elapsed_s\":round(time.perf_counter()-t0,2),\"sample_len\":len(txt)}; "
        "pathlib.Path(\"/tmp/loopgraft_eval_out/base_commit_summary.json\").write_text(json.dumps(res,indent=2)); "
        "print(json.dumps(res))'; fi"
    )
    clean_env = {k: v for k, v in os.environ.items() if "KEY" not in k and "TOKEN" not in k}
    clean_env["PYTHONPATH"] = str(base_dir)
    t_base0 = time.perf_counter()
    base_proc = subprocess.run(
        ["bash", "-c", base_cmd],
        cwd=base_dir,
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    base_wall_s = round(time.perf_counter() - t_base0, 2)
    base_summary = json.loads((out_dir / "base_commit_summary.json").read_text(encoding="utf-8"))

    # 5. Run the work checkout evaluation in /tmp/fresh_work (ZERO tokens, outputs in /tmp/loopgraft_eval_out)
    work_env = {k: v for k, v in os.environ.items() if "KEY" not in k and "TOKEN" not in k}
    work_env["PYTHONPATH"] = str(work_dir)
    work_cmd = [
        "python3",
        "loopgraft/eval/reproduce_eval.py",
        "--out_dir",
        "/tmp/loopgraft_eval_out",
        "--data_dir",
        "/mnt/halo/clean_repro_data",
        "--adapter_path",
        "/mnt/halo/hf_export/rlrh_arm5a_pa30_s42",
        "--max_new_tokens",
        str(max_new_tokens),
        "--seed",
        str(seed),
        "--report_to",
        "none",
    ]
    t_work0 = time.perf_counter()
    work_proc = subprocess.run(
        work_cmd,
        cwd=work_dir,
        env=work_env,
        capture_output=True,
        text=True,
        check=True,
    )
    work_wall_s = round(time.perf_counter() - t_work0, 2)
    work_summary = json.loads((out_dir / "reproduce_summary.json").read_text(encoding="utf-8"))

    # Confirm zero dirty files written inside fresh_work or fresh_base
    git_dirty_base = subprocess.run(["git", "status", "--porcelain"], cwd=base_dir, capture_output=True, text=True).stdout
    return {
        "base_commit": BASE_COMMIT,
        "image": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        "clone_base_s": clone_s,
        "recipe_check_stdout": recipe_res.stdout.strip(),
        "base_commit_wall_s": base_wall_s,
        "base_commit_stdout": base_proc.stdout.strip(),
        "base_commit_summary": base_summary,
        "base_commit_git_dirty": git_dirty_base.strip(),
        "work_wall_s": work_wall_s,
        "work_wall_min": round(work_wall_s / 60.0, 2),
        "work_stdout": work_proc.stdout.strip(),
        "work_summary": work_summary,
    }


@app.local_entrypoint()
def main(mode: str = "preflight_cpu", max_new_tokens: int = 1536, seed: int = 42) -> None:
    if mode == "preflight_cpu":
        print("Preflight estimate (preflight_cpu): 2-vCPU Modal (~1m, ~$0.002), $0.00 GPU, $0.00 external API.")
        print("Cumulative spend impact: Modal +$0.002 (well inside $36.78 billed headroom).")
        print("Outputs stage to /mnt/halo/{hf_export,clean_repro_data}.")
        split_files = ("rlrh_test.jsonl", "ood_fresh_test.jsonl", "clean_capability_test.jsonl", "countdown_test.jsonl")
        data_bytes = {
            fname: (REPO_ROOT / "loopgraft" / "data" / fname).read_bytes()
            for fname in split_files
        }
        res = preflight_stage_cpu.remote(data_bytes)
        print(json.dumps(res, indent=2))
        return

    if mode == "verify_clean_repro":
        n_files, tar_mb = _create_clean_work_tarball(WORK_BUNDLE_LOCAL)
        print(
            f"Preflight estimate (verify_clean_repro): 1x B200 (blackwell-1.3.0) x ~0.22 hr (~13 min; max 0.5 hr) "
            f"x $6.25/hr ~= $1.38 (worst-case $3.13)."
        )
        print("Cumulative Modal spend after job: ~$164.60 / $200.00 billed pool (~$35.40 headroom remaining; <$15 One-Way Door).")
        print(f"Packaged {n_files} clean repo files ({tar_mb} MB) and saving report to loopgraft/results/clean_repro_verification.json.")
        res = run_clean_repro_b200.remote(
            work_tar_bytes=WORK_BUNDLE_LOCAL.read_bytes(),
            max_new_tokens=max_new_tokens,
            seed=seed,
        )
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_DIR / "clean_repro_verification.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Saved clean-checkout verification report to {out_path}")
        print(f"base_commit_wall_s={res['base_commit_wall_s']} | work_wall_s={res['work_wall_s']} ({res['work_wall_min']} min)")
        print("work_stdout:\n" + res["work_stdout"])
        return

    raise ValueError(f"Unknown mode {mode!r}; expected 'preflight_cpu' or 'verify_clean_repro'.")
