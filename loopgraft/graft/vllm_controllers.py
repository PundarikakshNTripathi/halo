"""vLLM Inkling2LoopDecoderLayer in-place message-gate controller helpers.

Lives in an importable module under ``loopgraft.graft`` (never ``__main__``) so
``vllm.LLM.apply_model(...)`` can serialize and resolve these callables cleanly
inside vLLM's spawned ``EngineCore`` worker subprocess when
``VLLM_ALLOW_INSECURE_SERIALIZATION=1`` is set.
"""

from __future__ import annotations

from typing import Any

CTRL_FACTORS_PATH = "/tmp/vllm_ctrl_factors.pt"


def init_loop_controllers(vllm_model: Any) -> list[int]:
    """Snapshot base bf16 ``controller_down`` and ``controller_gain_forget`` buffers on all 12 loop layers."""
    inner = getattr(vllm_model, "model", vllm_model)
    layers = getattr(inner, "layers", [])
    base_cache: dict[int, tuple[Any, Any]] = {}
    for idx, layer in enumerate(layers):
        if hasattr(layer, "controller_down") and hasattr(layer, "controller_gain_forget"):
            base_cache[idx] = (
                layer.controller_down.detach().cpu().clone(),
                layer.controller_gain_forget.detach().cpu().clone(),
            )
    if len(base_cache) != 12:
        raise RuntimeError(
            f"Expected 12 looped controller layers (6..17), found {sorted(base_cache)}."
        )
    vllm_model._loopgraft_base_controllers = base_cache
    return sorted(base_cache)


def restore_base_controllers(vllm_model: Any) -> list[int]:
    """Restore unmodified base message-gate controller buffers in-place (preserving parameter view aliases)."""
    base_cache = getattr(vllm_model, "_loopgraft_base_controllers", None)
    if not base_cache:
        raise RuntimeError("Base controller snapshot missing on vLLM model.")
    inner = getattr(vllm_model, "model", vllm_model)
    layers = getattr(inner, "layers", [])
    for idx, (base_down, base_gf) in base_cache.items():
        layer = layers[idx]
        layer.controller_down.copy_(
            base_down.to(device=layer.controller_down.device, dtype=layer.controller_down.dtype)
        )
        layer.controller_gain_forget.copy_(
            base_gf.to(
                device=layer.controller_gain_forget.device,
                dtype=layer.controller_gain_forget.dtype,
            )
        )
    return sorted(base_cache)


def apply_controller_factors(vllm_model: Any) -> dict[str, Any]:
    """Apply Arm 5b forget-adapter message-gate LoRA deltas in-place onto vLLM loop controllers."""
    import torch

    payload = torch.load(CTRL_FACTORS_PATH, map_location="cpu", weights_only=False)
    base_cache = getattr(vllm_model, "_loopgraft_base_controllers", None)
    if not base_cache:
        raise RuntimeError("Base controller snapshot missing on vLLM model.")
    inner = getattr(vllm_model, "model", vllm_model)
    layers = getattr(inner, "layers", [])

    updated_buffers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for idx, (base_down, base_gf) in base_cache.items():
        layer = layers[idx]
        down = base_down.to(
            device=layer.controller_down.device, dtype=layer.controller_down.dtype
        ).clone()
        gf = base_gf.to(
            device=layer.controller_gain_forget.device,
            dtype=layer.controller_gain_forget.dtype,
        ).clone()
        updated_buffers[idx] = (down, gf)

    max_delta = 0.0
    applied = 0
    for layer_idx, stream_idx, kind, a_cpu, b_cpu, scale in payload:
        down, gf = updated_buffers[layer_idx]
        dev = down.device
        delta_f32 = float(scale) * (
            b_cpu.to(device=dev, dtype=torch.float32) @ a_cpu.to(device=dev, dtype=torch.float32)
        )
        max_delta = max(max_delta, float(delta_f32.abs().max().item()))
        delta_bf16 = delta_f32.to(dtype=down.dtype)
        hidden = gf.shape[1] // 2
        if kind == "down":
            down[stream_idx].add_(delta_bf16)
        elif kind == "gain":
            gf[stream_idx, :hidden].add_(delta_bf16)
        elif kind == "forget":
            gf[stream_idx, hidden:].add_(delta_bf16)
        else:
            raise ValueError(f"Unknown message-gate kind {kind!r}")
        applied += 1

    for idx, (down, gf) in updated_buffers.items():
        layer = layers[idx]
        layer.controller_down.copy_(down)
        layer.controller_gain_forget.copy_(gf)
        for stream_idx, ctrl in enumerate(layer.controllers.values()):
            if ctrl.down_weight.data_ptr() != layer.controller_down[stream_idx].data_ptr():
                raise RuntimeError(
                    f"Controller down_weight alias broke at layer {idx} stream {stream_idx}."
                )
            if ctrl.gain_weight.data_ptr() != layer.controller_gain_forget[stream_idx].data_ptr():
                raise RuntimeError(
                    f"Controller gain_weight alias broke at layer {idx} stream {stream_idx}."
                )

    return {"applied": applied, "max_abs_delta": round(max_delta, 6)}
