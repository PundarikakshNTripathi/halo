"""Dual-LoRA targeting, activation, parameter grouping, and safe forget-adapter removal for Inkling-2-Mini."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

import torch
import torch.nn as nn

try:
    from peft import LoraConfig, get_peft_model

    from halo.model_loading.parallel.peft_setup import resolve_lora_target_modules
    from halo.models.peft_targets import lora_target_paths

    _HAS_HALO_PEFT = True
except ImportError:  # Host CPU .venv lacks transformers/peft; container runs real PEFT.
    LoraConfig = None
    get_peft_model = None
    resolve_lora_target_modules = None
    lora_target_paths = None
    _HAS_HALO_PEFT = False

RETAIN_ADAPTER_NAME = "default"
FORGET_ADAPTER_NAME = "forget"

RETAIN_TARGET_REGEX = (
    r".*language_model\.layers\.\d+\.self_attn\."
    r"(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)
UNIFORM_FORGET_REGEX = RETAIN_TARGET_REGEX
LOOP_CORE_FORGET_REGEX = (
    r".*language_model\.layers\.(?:[6-9]|1[0-7])\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear|"
    r"(?:q|k|v|mlp)_message_gate\.(?:down_proj|forget_gate_proj|message_gate_proj))"
)

INKLING_LOOP_LAYER_START = 6
INKLING_LOOP_LAYER_END = 17
INKLING_ATTN_LINEAR_COUNT = 120
INKLING_LOOP_ATTN_LINEAR_COUNT = 60
INKLING_MESSAGE_GATE_PREFIXES = (
    "q_message_gate",
    "k_message_gate",
    "v_message_gate",
    "mlp_message_gate",
)
INKLING_MESSAGE_GATE_PROJECTIONS = (
    "down_proj",
    "forget_gate_proj",
    "message_gate_proj",
)
INKLING_LOOP_GATE_PROJECTION_COUNT = 144

# Matches ONLY PEFT LoRA / tuner container keys, never Inkling's native `forget_gate_proj`.
_PEFT_ADAPTER_KEY_RE = re.compile(
    r"(?:^|\.)(?:lora_A|lora_B|lora_embedding_A|lora_embedding_B|lora_magnitude_vector|modules_to_save)"
    r"\.([^.]+)(?:\.|$)"
)
_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_PEFT_TUNER_DICT_ATTRS = (
    "lora_A",
    "lora_B",
    "lora_embedding_A",
    "lora_embedding_B",
    "lora_magnitude_vector",
    "lora_dropout",
    "scaling",
    "lora_alpha",
    "r",
    "modules_to_save",
)

ForgetVariant = Literal["uniform", "loop_core"]


def forget_target_regex(variant: ForgetVariant) -> str:
    """Return the LoRA target regex for the requested forget-adapter scope."""
    if variant == "uniform":
        return UNIFORM_FORGET_REGEX
    if variant == "loop_core":
        return LOOP_CORE_FORGET_REGEX
    raise ValueError(f"Unknown forget_variant {variant!r}; expected 'uniform' or 'loop_core'.")


def extract_peft_adapter_name(name: str) -> str | None:
    """Extract the PEFT adapter name from a parameter or state-dict key, or None for base weights.

    Scoped strictly to PEFT tuner containers so base modules such as Inkling-2-Mini's
    native ``forget_gate_proj`` never collide with the ``"forget"`` adapter.
    """
    match = _PEFT_ADAPTER_KEY_RE.search(name)
    return match.group(1) if match is not None else None


def is_retain_param_name(name: str) -> bool:
    """True iff ``name`` belongs to the retain (``"default"``) PEFT adapter."""
    return extract_peft_adapter_name(name) == RETAIN_ADAPTER_NAME


def is_forget_param_name(name: str) -> bool:
    """True iff ``name`` belongs to the forget (``"forget"``) PEFT adapter."""
    return extract_peft_adapter_name(name) == FORGET_ADAPTER_NAME


def match_target_modules(model: nn.Module, pattern: str) -> list[str]:
    """Return sorted module paths in ``model`` matching ``pattern`` via ``re.fullmatch``."""
    compiled = re.compile(pattern)
    return sorted(name for name, _ in model.named_modules() if name and compiled.fullmatch(name) is not None)


def validate_inkling_targets(
    retain_modules: Sequence[str],
    forget_modules: Sequence[str],
    *,
    forget_variant: ForgetVariant = "loop_core",
    strict_inkling_counts: bool = False,
) -> dict[str, int]:
    """Verify Inkling-2-Mini LoRA target module sets contain no vision/expert leaks and match scope."""
    retain_list = sorted(retain_modules)
    forget_list = sorted(forget_modules)
    if not retain_list:
        raise ValueError("Retain LoRA regex matched zero modules.")
    if not forget_list:
        raise ValueError(f"Forget LoRA regex ({forget_variant}) matched zero modules.")

    leaked = [m for m in (*retain_list, *forget_list) if "vision_tower" in m or ".experts." in m]
    if leaked:
        raise ValueError(f"LoRA target leaked into vision_tower or experts: {leaked[:5]}")

    bad_retain = [m for m in retain_list if ".self_attn." not in m or not m.endswith(".linear")]
    if bad_retain:
        raise ValueError(f"Retain target matched non-attention linear module(s): {bad_retain[:5]}")

    if forget_variant == "loop_core":
        outside_loop = []
        for mod_name in forget_list:
            m = _LAYER_IDX_RE.search(mod_name)
            if m is None or not (INKLING_LOOP_LAYER_START <= int(m.group(1)) <= INKLING_LOOP_LAYER_END):
                outside_loop.append(mod_name)
        if outside_loop:
            raise ValueError(
                f"Loop-Core forget target matched layer(s) outside {INKLING_LOOP_LAYER_START}.."
                f"{INKLING_LOOP_LAYER_END}: {outside_loop[:5]}"
            )
        forget_attn = [m for m in forget_list if ".self_attn." in m]
        forget_gates = [m for m in forget_list if "_message_gate." in m]
        if len(forget_attn) + len(forget_gates) != len(forget_list):
            other = [m for m in forget_list if m not in set(forget_attn) and m not in set(forget_gates)]
            raise ValueError(f"Loop-Core forget target matched unexpected module(s): {other[:5]}")
    elif forget_variant == "uniform":
        forget_attn = [m for m in forget_list if ".self_attn." in m]
        forget_gates = []
        if set(forget_list) != set(retain_list):
            raise ValueError("Uniform forget targets must match retain attention targets identically.")
    else:
        raise ValueError(f"Unknown forget_variant {forget_variant!r}.")

    if strict_inkling_counts:
        if len(retain_list) != INKLING_ATTN_LINEAR_COUNT:
            raise ValueError(
                f"Expected {INKLING_ATTN_LINEAR_COUNT} retain attention modules on Inkling-2-Mini, "
                f"got {len(retain_list)}."
            )
        if forget_variant == "loop_core":
            if len(forget_attn) != INKLING_LOOP_ATTN_LINEAR_COUNT:
                raise ValueError(
                    f"Expected {INKLING_LOOP_ATTN_LINEAR_COUNT} looped attention modules, got {len(forget_attn)}."
                )
            if len(forget_gates) != INKLING_LOOP_GATE_PROJECTION_COUNT:
                raise ValueError(
                    f"Expected {INKLING_LOOP_GATE_PROJECTION_COUNT} message-gate projections, got {len(forget_gates)}."
                )
            for prefix in INKLING_MESSAGE_GATE_PREFIXES:
                for proj in INKLING_MESSAGE_GATE_PROJECTIONS:
                    count = sum(1 for m in forget_gates if f".{prefix}.{proj}" in m)
                    expected = INKLING_LOOP_LAYER_END - INKLING_LOOP_LAYER_START + 1
                    if count != expected:
                        raise ValueError(f"Expected {expected} matches for {prefix}.{proj}, got {count}.")
        elif len(forget_list) != INKLING_ATTN_LINEAR_COUNT:
            raise ValueError(
                f"Expected {INKLING_ATTN_LINEAR_COUNT} uniform forget modules, got {len(forget_list)}."
            )

    return {
        "retain_modules": len(retain_list),
        "forget_modules": len(forget_list),
        "forget_attn_modules": len(forget_attn),
        "forget_gate_modules": len(forget_gates),
    }


def collect_dual_adapter_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return ``(retain_params, forget_params)`` scoped strictly to LoRA adapter weights."""
    retain_params: list[nn.Parameter] = []
    forget_params: list[nn.Parameter] = []
    seen_retain: set[int] = set()
    seen_forget: set[int] = set()

    for name, param in model.named_parameters():
        adapter = extract_peft_adapter_name(name)
        if adapter == RETAIN_ADAPTER_NAME and id(param) not in seen_retain:
            retain_params.append(param)
            seen_retain.add(id(param))
        elif adapter == FORGET_ADAPTER_NAME and id(param) not in seen_forget:
            forget_params.append(param)
            seen_forget.add(id(param))

    return retain_params, forget_params


def set_active_adapters(model: nn.Module, adapters: str | Sequence[str]) -> None:
    """Set active PEFT adapter(s), routing through ``model.base_model.set_adapter`` when present."""
    adapter_arg: str | list[str]
    if isinstance(adapters, str):
        adapter_arg = adapters
    else:
        adapter_arg = list(adapters)

    base = getattr(model, "base_model", None)
    if base is not None and hasattr(base, "set_adapter"):
        base.set_adapter(adapter_arg)
    elif hasattr(model, "set_adapter"):
        model.set_adapter(adapter_arg)
    else:
        raise AttributeError(f"Model {type(model).__name__} does not expose set_adapter(...).")


def activate_both_adapters(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Activate ``["default", "forget"]`` together and verify both adapters require gradients."""
    set_active_adapters(model, [RETAIN_ADAPTER_NAME, FORGET_ADAPTER_NAME])
    active = getattr(model, "active_adapters", None)
    if active is not None and list(active) != [RETAIN_ADAPTER_NAME, FORGET_ADAPTER_NAME]:
        raise RuntimeError(f"Failed to activate both adapters: active_adapters={list(active)!r}")

    retain_params, forget_params = collect_dual_adapter_params(model)
    if not retain_params or not forget_params:
        raise RuntimeError(
            f"Dual-adapter activation requires both '{RETAIN_ADAPTER_NAME}' and '{FORGET_ADAPTER_NAME}' "
            f"params (got {len(retain_params)} retain, {len(forget_params)} forget)."
        )
    frozen = [
        name
        for name, param in model.named_parameters()
        if extract_peft_adapter_name(name) in (RETAIN_ADAPTER_NAME, FORGET_ADAPTER_NAME) and not param.requires_grad
    ]
    if frozen:
        raise RuntimeError(
            f"Adapter parameter(s) remained requires_grad=False after set_adapter(['default', 'forget']): "
            f"{frozen[:5]}"
        )
    return retain_params, forget_params


def activate_retain_only(model: nn.Module) -> None:
    """Activate only the ``"default"`` retain adapter (used for anchor pass C and deployment)."""
    set_active_adapters(model, RETAIN_ADAPTER_NAME)


def activate_forget_only(model: nn.Module) -> None:
    """Activate only the ``"forget"`` adapter (used for forget-only ablation mode)."""
    set_active_adapters(model, FORGET_ADAPTER_NAME)


def verify_no_forget_adapter(model: nn.Module) -> None:
    """Raise if any ``"forget"`` LoRA adapter config, parameter, or state_dict entry remains.

    Base parameters such as Inkling-2-Mini's native ``forget_gate_proj`` are ignored cleanly.
    """
    peft_cfg = getattr(model, "peft_config", None)
    if isinstance(peft_cfg, Mapping) and FORGET_ADAPTER_NAME in peft_cfg:
        raise RuntimeError(f"Adapter '{FORGET_ADAPTER_NAME}' still present in peft_config: {list(peft_cfg)}")

    param_leaks = [name for name, _ in model.named_parameters() if is_forget_param_name(name)]
    if param_leaks:
        raise RuntimeError(f"Forget LoRA parameter(s) still present after deletion: {param_leaks[:5]}")

    state_leaks = [key for key in model.state_dict() if is_forget_param_name(key)]
    if state_leaks:
        raise RuntimeError(f"Forget LoRA state_dict key(s) still present after deletion: {state_leaks[:5]}")

    for mod_name, module in model.named_modules():
        for attr in _PEFT_TUNER_DICT_ATTRS:
            container = getattr(module, attr, None)
            if isinstance(container, (Mapping, nn.ModuleDict, nn.ParameterDict)) and FORGET_ADAPTER_NAME in container:
                raise RuntimeError(f"Forget adapter key still in {mod_name}.{attr}")
        active = getattr(module, "active_adapters", None)
        if isinstance(active, Iterable) and not isinstance(active, (str, bytes)) and FORGET_ADAPTER_NAME in active:
            raise RuntimeError(f"Forget adapter still active on {mod_name}: {list(active)!r}")


def safe_delete_forget_adapter(model: nn.Module) -> None:
    """Activate ``"default"``, delete ``"forget"``, and verify zero forget LoRA tensors remain."""
    peft_cfg = getattr(model, "peft_config", None)
    if isinstance(peft_cfg, Mapping) and RETAIN_ADAPTER_NAME in peft_cfg:
        activate_retain_only(model)
    if not hasattr(model, "delete_adapter"):
        raise AttributeError(f"Model {type(model).__name__} does not implement delete_adapter(...).")
    model.delete_adapter(FORGET_ADAPTER_NAME)
    verify_no_forget_adapter(model)


def attach_inkling_dual_lora(
    model: nn.Module,
    *,
    r: int = 16,
    lora_alpha: int = 32,
    forget_variant: ForgetVariant = "loop_core",
    retain_regex: str = RETAIN_TARGET_REGEX,
    forget_regex: str | None = None,
    strict_inkling_counts: bool = False,
    enable_input_grads: bool = True,
) -> tuple[nn.Module, dict[str, int]]:
    """Wrap an unwrapped Inkling-2-Mini model with ``"default"`` (retain) and ``"forget"`` PEFT LoRAs.

    Follows Halo 1.3.0's ``lora_target_paths`` + ``resolve_lora_target_modules`` contract,
    immediately activates ``["default", "forget"]``, verifies non-frozen parameters, and enables
    input grads before Trainer / optimizer construction.
    """
    if not _HAS_HALO_PEFT:
        raise ImportError(
            "attach_inkling_dual_lora requires peft and halo (available inside the Halo container)."
        )
    resolved_forget_regex = forget_regex if forget_regex is not None else forget_target_regex(forget_variant)

    retain_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        target_modules=retain_regex,
        task_type="CAUSAL_LM",
        use_dora=False,
    )
    retain_matched = lora_target_paths(model, retain_cfg)
    retain_cfg.target_modules = resolve_lora_target_modules(model, retain_cfg, retain_matched)
    if getattr(retain_cfg, "target_parameters", None):
        raise ValueError(f"Unexpected target_parameters on retain LoRA: {retain_cfg.target_parameters}")

    forget_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        target_modules=resolved_forget_regex,
        task_type="CAUSAL_LM",
        use_dora=False,
    )
    forget_matched = lora_target_paths(model, forget_cfg)
    forget_cfg.target_modules = resolve_lora_target_modules(model, forget_cfg, forget_matched)
    if getattr(forget_cfg, "target_parameters", None):
        raise ValueError(f"Unexpected target_parameters on forget LoRA: {forget_cfg.target_parameters}")

    counts = validate_inkling_targets(
        retain_matched,
        forget_matched,
        forget_variant=forget_variant,
        strict_inkling_counts=strict_inkling_counts,
    )

    peft_model = get_peft_model(model, retain_cfg, adapter_name=RETAIN_ADAPTER_NAME)
    peft_model.add_adapter(FORGET_ADAPTER_NAME, forget_cfg)
    retain_params, forget_params = activate_both_adapters(peft_model)
    if enable_input_grads and hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()

    counts["retain_params"] = sum(p.numel() for p in retain_params)
    counts["forget_params"] = sum(p.numel() for p in forget_params)
    return peft_model, counts


_GATE_PREFIX_TO_STREAM_IDX: dict[str, int] = {
    "q_message_gate": 0,
    "k_message_gate": 1,
    "v_message_gate": 2,
    "mlp_message_gate": 3,
}
_GATE_PROJ_TO_KIND: dict[str, str] = {
    "down_proj": "down",
    "message_gate_proj": "gain",
    "forget_gate_proj": "forget",
}


def _adapter_scaling(peft_cfg: Any) -> float:
    r = int(getattr(peft_cfg, "r"))
    alpha = float(getattr(peft_cfg, "lora_alpha"))
    if getattr(peft_cfg, "use_rslora", False):
        return alpha / (r**0.5)
    return alpha / float(r)


def _strip_adapter_segment(param_name: str, adapter_name: str) -> str | None:
    for marker in (".lora_A.", ".lora_B."):
        needle = f"{marker}{adapter_name}."
        if needle in param_name:
            prefix, suffix = param_name.split(needle, 1)
            return f"{prefix}{marker}{suffix}"
        tail = f"{marker}{adapter_name}"
        if param_name.endswith(tail):
            prefix = param_name[: -len(tail)]
            return f"{prefix}{marker}weight"
    return None


def _collect_peft_state_for_adapter(model: nn.Module, adapter_name: str) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if extract_peft_adapter_name(name) != adapter_name:
            continue
        stripped = _strip_adapter_segment(name, adapter_name)
        if stripped is None:
            continue
        out[stripped] = param.detach()
    return out


def build_combined_attn_lora_state(
    model: nn.Module,
    *,
    retain_adapter: str = RETAIN_ADAPTER_NAME,
    forget_adapter: str = FORGET_ADAPTER_NAME,
) -> tuple[dict[str, torch.Tensor], int, float]:
    """Combine ``retain_adapter`` and attention-level ``forget_adapter`` into a single rank-``r_R + r_F`` state dict.

    Returns ``(combined_state, combined_rank, scaling=1.0)`` where ``s_R`` and ``s_F`` are already folded into
    ``lora_B`` in float32, and non-loop layers lacking ``forget_adapter`` are zero-padded in the forget slots so
    all attention modules share a uniform rank for vLLM ``LoRARequest`` serving.
    """
    peft_cfg = getattr(model, "peft_config", None)
    if not isinstance(peft_cfg, Mapping) or retain_adapter not in peft_cfg:
        raise ValueError(f"Model lacks PEFT config for '{retain_adapter}'.")
    r_retain = int(getattr(peft_cfg[retain_adapter], "r"))
    s_retain = _adapter_scaling(peft_cfg[retain_adapter])

    state_r = _collect_peft_state_for_adapter(model, retain_adapter)
    if not state_r:
        raise RuntimeError(f"No LoRA parameters found for adapter '{retain_adapter}'.")

    has_forget = forget_adapter in peft_cfg
    r_forget = int(getattr(peft_cfg[forget_adapter], "r")) if has_forget else 0
    s_forget = _adapter_scaling(peft_cfg[forget_adapter]) if has_forget else 0.0
    state_f = _collect_peft_state_for_adapter(model, forget_adapter) if has_forget else {}

    if not has_forget or not state_f:
        combined: dict[str, torch.Tensor] = {}
        for key, tensor in state_r.items():
            combined[key] = (tensor.float() * s_retain) if ".lora_B." in key else tensor.clone()
        return combined, r_retain, 1.0

    combined_rank = r_retain + r_forget
    combined = {}
    retain_a_keys = sorted(k for k in state_r if k.endswith(".lora_A.weight"))
    for a_key in retain_a_keys:
        b_key = a_key[: -len(".lora_A.weight")] + ".lora_B.weight"
        a_r = state_r[a_key]
        b_r = state_r[b_key]
        if a_key in state_f:
            a_f = state_f[a_key]
            b_f = state_f[b_key]
            a_comb = torch.cat([a_r, a_f], dim=0)
            b_comb = torch.cat([b_r.float() * s_retain, b_f.float() * s_forget], dim=1)
        else:
            a_pad = torch.zeros((r_forget, a_r.shape[1]), dtype=a_r.dtype, device=a_r.device)
            b_pad = torch.zeros((b_r.shape[0], r_forget), dtype=torch.float32, device=b_r.device)
            a_comb = torch.cat([a_r, a_pad], dim=0)
            b_comb = torch.cat([b_r.float() * s_retain, b_pad], dim=1)
        combined[a_key] = a_comb
        combined[b_key] = b_comb

    return combined, combined_rank, 1.0


def extract_message_gate_lora_factors(
    model: nn.Module,
    *,
    forget_adapter: str = FORGET_ADAPTER_NAME,
) -> list[tuple[int, int, str, torch.Tensor, torch.Tensor, float]]:
    """Extract ``(layer_idx, stream_idx, kind, A_bf16_cpu, B_bf16_cpu, scaling)`` for all message-gate adapters.

    Used by vLLM's ``Inkling2LoopDecoderLayer`` serving path where message controllers run as fused buffers
    rather than ``BaseLayerWithLoRA`` modules.
    """
    peft_cfg = getattr(model, "peft_config", None)
    if not isinstance(peft_cfg, Mapping) or forget_adapter not in peft_cfg:
        return []
    scale = _adapter_scaling(peft_cfg[forget_adapter])
    state_f = _collect_peft_state_for_adapter(model, forget_adapter)
    factors: list[tuple[int, int, str, torch.Tensor, torch.Tensor, float]] = []

    for a_key in sorted(k for k in state_f if "_message_gate." in k and k.endswith(".lora_A.weight")):
        layer_match = _LAYER_IDX_RE.search(a_key)
        if layer_match is None:
            raise ValueError(f"Message-gate adapter key missing layer index: {a_key}")
        layer_idx = int(layer_match.group(1))
        gate_prefix = next((g for g in _GATE_PREFIX_TO_STREAM_IDX if f".{g}." in a_key), None)
        proj_name = next((p for p in _GATE_PROJ_TO_KIND if f".{p}." in a_key), None)
        if gate_prefix is None or proj_name is None:
            raise ValueError(f"Unrecognized message-gate key layout: {a_key}")
        b_key = a_key[: -len(".lora_A.weight")] + ".lora_B.weight"
        a_cpu = state_f[a_key].detach().to(device="cpu", dtype=torch.bfloat16, copy=True).contiguous()
        b_cpu = state_f[b_key].detach().to(device="cpu", dtype=torch.bfloat16, copy=True).contiguous()
        factors.append(
            (
                layer_idx,
                _GATE_PREFIX_TO_STREAM_IDX[gate_prefix],
                _GATE_PROJ_TO_KIND[proj_name],
                a_cpu,
                b_cpu,
                float(scale),
            )
        )
    return factors
