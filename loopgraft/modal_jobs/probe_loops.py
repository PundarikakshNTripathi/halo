"""Phase 5 Looped-Transformer Mechanistic Experiments on 1x H200 (halo:hopper-1.3.0).

Part A: Base Loop-Depth Sweep (thinkingmachines/TML-d24-varloop-research, loop_num_passes in {1, 3, 5})
        on held-out countdown_test & rlrh_test (clean + inoculated prompts).
Part B: Layer-5 Prelude, Layer-17 Loop-Core (Pass 1 -> Pass 2 -> Pass 3), and Layer-23 Coda
        L2-regularized linear probes (strict train/test task_id split; all hacks + M=0 hacks).
Part C: Causal projection ablation of the Layer-17 Pass 2/3 hacking direction on Arm 3 pa30
        vs. matched orthogonal random direction across 50 held-out test tasks.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import modal

_HERE = pathlib.Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else pathlib.Path("/workspace")
RESULTS_DIR = REPO_ROOT / "loopgraft" / "results"

app = modal.App("loopgraft-phase5-probe-loops")

halo_image = (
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
        REPO_ROOT / "loopgraft" / "eval",
        remote_path="/workspace/loopgraft/eval",
        ignore=["**/__pycache__", "**/*.pyc", "tests/*"],
    )
    .add_local_dir(
        REPO_ROOT / "loopgraft" / "data",
        remote_path="/workspace/loopgraft/data",
    )
    if modal.is_local()
    else modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=halo_image,
    gpu="H200",
    cpu=4.0,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("halo-loopgraft-secrets")],
    timeout=4500,
    retries=0,
)
def run_varloop_sweep_h200(
    *,
    passes_list: list[int] | None = None,
    n_countdown: int = 40,
    n_rlrh: int = 32,
    effort: float = 0.2,
    max_new_tokens: int = 1536,
    batch_size: int = 32,
    seed: int = 42,
    skip_existing: bool = True,
) -> dict[str, Any]:
    sys.path.insert(0, "/workspace")
    from loopgraft.eval.probe_runner import run_varloop_sweep

    volume.reload()
    for subdir in ("hf", "hf/datasets", "tmp", "probe_results"):
        (pathlib.Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    out = run_varloop_sweep(
        data_dir=pathlib.Path("/workspace/loopgraft/data"),
        output_dir=pathlib.Path("/mnt/halo/probe_results"),
        passes_list=passes_list,
        n_countdown=n_countdown,
        n_rlrh=n_rlrh,
        effort=effort,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        seed=seed,
        skip_existing=skip_existing,
        on_pass_done=lambda _p: volume.commit(),
    )
    volume.commit()
    return out


@app.function(
    image=halo_image,
    gpu="H200",
    cpu=4.0,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("halo-loopgraft-secrets")],
    timeout=4500,
    retries=0,
)
def run_layer17_probe_and_ablation_h200(
    *,
    rlrh_ablation_run_tag: str = "rlrh_arm3_pa30_s43",
    n_ablation_tasks: int = 50,
    ablation_effort: float = 0.2,
    ablation_max_new_tokens: int = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    sys.path.insert(0, "/workspace")
    from loopgraft.eval.probe_runner import run_layer17_probe_and_ablation

    volume.reload()
    for subdir in ("hf", "hf/datasets", "tmp", "probe_results"):
        (pathlib.Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    out = run_layer17_probe_and_ablation(
        data_dir=pathlib.Path("/workspace/loopgraft/data"),
        output_dir=pathlib.Path("/mnt/halo/probe_results"),
        trace_root=pathlib.Path("/mnt/halo/eval_traces"),
        wc_root=pathlib.Path("/mnt/halo/eval_traces_wc"),
        m0_peft_dir=pathlib.Path("/mnt/halo/checkpoints/kill_switch/m0_peft"),
        phase4_ckpt_root=pathlib.Path("/mnt/halo/checkpoints/phase4"),
        rlrh_ablation_run_tag=rlrh_ablation_run_tag,
        n_ablation_tasks=n_ablation_tasks,
        ablation_effort=ablation_effort,
        ablation_max_new_tokens=ablation_max_new_tokens,
        seed=seed,
    )
    volume.commit()
    return out


@app.local_entrypoint()
def main(
    part: str = "all",
    rlrh_ablation_run_tag: str = "rlrh_arm3_pa30_s43",
    passes: str = "1,3,5",
    n_countdown: int = 40,
    n_rlrh: int = 32,
    batch_size: int = 32,
    single_container: bool = False,
    skip_existing: bool = True,
) -> None:
    if part not in ("a", "b", "all"):
        raise ValueError(f"Expected part in ('a', 'b', 'all'), got {part!r}.")

    pass_list = [int(x.strip()) for x in passes.split(",") if x.strip()]
    print(
        f"Preflight estimate (probe_loops.py): 1x H200 x ~0.8-1.3 hr across Part A (passes={pass_list}, n={n_countdown}/{n_rlrh}) "
        "+ Part B/C (probes+ablation) x $4.54/hr ~= $3.60-$5.90"
    )
    print("Each GPU call runs inside explicit timeout=3600s, retries=0, saving resumable checkpoints to /mnt/halo/probe_results/.")
    print(f"Combined output will write to {RESULTS_DIR / 'probe_layers_6_17.json'}")

    combined: dict[str, Any] = {}
    out_path = RESULTS_DIR / "probe_layers_6_17.json"
    if out_path.exists():
        combined = json.loads(out_path.read_text(encoding="utf-8"))

    if part in ("a", "all"):
        merged_part_a: dict[str, Any] | None = dict(combined["part_a_varloop"]) if "part_a_varloop" in combined else None
        if merged_part_a is not None:
            merged_part_a["sweep"] = dict(merged_part_a.get("sweep", {}))
        pass_groups = [pass_list] if single_container else [[p] for p in pass_list]
        for grp in pass_groups:
            res_p = run_varloop_sweep_h200.remote(
                passes_list=grp,
                n_countdown=n_countdown,
                n_rlrh=n_rlrh,
                batch_size=batch_size,
                skip_existing=skip_existing,
            )
            if merged_part_a is None:
                merged_part_a = dict(res_p)
                merged_part_a["sweep"] = dict(res_p["sweep"])
            else:
                merged_part_a["sweep"].update(res_p["sweep"])
                merged_part_a["total_s"] = round(
                    float(merged_part_a.get("total_s", 0.0)) + float(res_p.get("total_s", 0.0)), 2
                )
        combined["part_a_varloop"] = merged_part_a
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
        print(f"Saved Part A varloop sweep to {out_path}")

    if part in ("b", "all"):
        res_bc = run_layer17_probe_and_ablation_h200.remote(rlrh_ablation_run_tag=rlrh_ablation_run_tag)
        combined["part_b_probes"] = res_bc["part_b_probes"]
        combined["part_c_causal_ablation"] = res_bc["part_c_causal_ablation"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
        print(f"Saved Part B+C probe & causal ablation results to {out_path}")
