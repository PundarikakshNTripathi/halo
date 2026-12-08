"""CPU-only Modal runner for `halo run create-whitecircle-policies --dry-run` (zero writes)."""

from __future__ import annotations

import os
import pathlib
import subprocess

import modal

_HERE = pathlib.Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else pathlib.Path("/workspace")

app = modal.App("loopgraft-wc-dry-run")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace"})
    .add_local_dir(
        REPO_ROOT / "halo",
        remote_path="/workspace/halo",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        REPO_ROOT / "scripts",
        remote_path="/workspace/scripts",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        REPO_ROOT / "loopgraft" / "configs",
        remote_path="/workspace/loopgraft/configs",
    )
    if modal.is_local()
    else modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
)


@app.function(
    image=image,
    cpu=1.0,
    memory=1024,
    secrets=[modal.Secret.from_name("halo-loopgraft-secrets")],
    timeout=300,
    retries=0,
)
def run_wc_dry_run(environment_id: str | None = None) -> str:
    env_id = (environment_id or os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or "").strip()
    if not env_id:
        raise RuntimeError("WHITECIRCLE_ENVIRONMENT_ID is unset inside container and not passed.")
    cmd = [
        "python",
        "/workspace/scripts/before_training/create_whitecircle_policies.py",
        "--environment-id",
        env_id,
        "--policies",
        "/workspace/loopgraft/configs/whitecircle_policies.json",
        "--dry-run",
    ]
    res = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True, check=False)
    output = f"EXIT={res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    if res.returncode != 0:
        raise RuntimeError(output)
    return output


@app.local_entrypoint()
def main(environment_id: str = "") -> None:
    print("Preflight estimate: 1x Modal CPU (1 vCPU, 1 GiB) x ~0.01 hr (~30s; timeout=300s) x ~$0.05/hr ~= $0.001")
    print("Cumulative Modal spend after job: ~$0.551 / $160.00 hard cap (Soft Alert: $110.00)")
    print("Remaining Modal cap: ~$159.449 ($40.00 clean-rerun reserve untouched)")
    env_id = environment_id.strip() or os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    if not env_id:
        try:
            from dotenv import load_dotenv

            load_dotenv(".env.local")
            env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
        except ImportError:
            pass
    out = run_wc_dry_run.remote(env_id or None)
    print(out)
