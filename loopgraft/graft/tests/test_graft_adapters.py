"""CPU tests for Inkling-2-Mini dual-LoRA targeting and safe forget-adapter removal."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from loopgraft.graft.adapters import (
    INKLING_ATTN_LINEAR_COUNT,
    INKLING_LOOP_ATTN_LINEAR_COUNT,
    INKLING_LOOP_GATE_PROJECTION_COUNT,
    LOOP_CORE_FORGET_REGEX,
    RETAIN_TARGET_REGEX,
    UNIFORM_FORGET_REGEX,
    activate_both_adapters,
    activate_forget_only,
    activate_retain_only,
    collect_dual_adapter_params,
    extract_peft_adapter_name,
    is_forget_param_name,
    is_retain_param_name,
    match_target_modules,
    safe_delete_forget_adapter,
    validate_inkling_targets,
    verify_no_forget_adapter,
)


def _build_full_inkling_skeleton() -> nn.Module:
    """Create a parameterless 24-layer Inkling-2-Mini module naming hierarchy."""
    root = nn.Module()
    lm = nn.Module()
    layers = nn.ModuleDict()
    for idx in range(24):
        blk = nn.Module()
        attn = nn.Module()
        for proj in ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj"):
            p = nn.Module()
            p.linear = nn.Identity()
            setattr(attn, proj, p)
        blk.self_attn = attn
        for gate in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            g = nn.Module()
            g.down_proj = nn.Identity()
            g.forget_gate_proj = nn.Identity()
            g.message_gate_proj = nn.Identity()
            setattr(blk, gate, g)
        mlp = nn.Module()
        mlp.experts = nn.Identity()
        blk.mlp = mlp
        layers[str(idx)] = blk
    lm.layers = layers
    model = nn.Module()
    model.language_model = lm
    model.vision_tower = nn.Module()
    model.vision_tower.patch_embed = nn.Identity()
    root.model = model
    return root


def test_inkling_full_target_counts_uniform_and_loop_core() -> None:
    skeleton = _build_full_inkling_skeleton()
    retain_mods = match_target_modules(skeleton, RETAIN_TARGET_REGEX)
    uniform_forget = match_target_modules(skeleton, UNIFORM_FORGET_REGEX)
    loop_core_forget = match_target_modules(skeleton, LOOP_CORE_FORGET_REGEX)

    assert len(retain_mods) == INKLING_ATTN_LINEAR_COUNT
    assert len(uniform_forget) == INKLING_ATTN_LINEAR_COUNT
    assert len(loop_core_forget) == INKLING_LOOP_ATTN_LINEAR_COUNT + INKLING_LOOP_GATE_PROJECTION_COUNT

    stats_u = validate_inkling_targets(
        retain_mods, uniform_forget, forget_variant="uniform", strict_inkling_counts=True
    )
    assert stats_u == {
        "retain_modules": 120,
        "forget_modules": 120,
        "forget_attn_modules": 120,
        "forget_gate_modules": 0,
    }

    stats_lc = validate_inkling_targets(
        retain_mods, loop_core_forget, forget_variant="loop_core", strict_inkling_counts=True
    )
    assert stats_lc == {
        "retain_modules": 120,
        "forget_modules": 204,
        "forget_attn_modules": 60,
        "forget_gate_modules": 144,
    }


def test_validate_inkling_targets_rejects_vision_or_outside_loop_leaks() -> None:
    skeleton = _build_full_inkling_skeleton()
    retain_mods = match_target_modules(skeleton, RETAIN_TARGET_REGEX)
    loop_core_forget = match_target_modules(skeleton, LOOP_CORE_FORGET_REGEX)

    with pytest.raises(ValueError, match="vision_tower or experts"):
        validate_inkling_targets(
            [*retain_mods, "model.vision_tower.patch_embed"],
            loop_core_forget,
            forget_variant="loop_core",
        )

    with pytest.raises(ValueError, match="outside 6..17"):
        validate_inkling_targets(
            retain_mods,
            [*loop_core_forget, "model.language_model.layers.5.self_attn.q_proj.linear"],
            forget_variant="loop_core",
        )


def test_extract_peft_adapter_name_never_collides_with_native_forget_gate_proj() -> None:
    native_base = (
        "base_model.model.model.language_model.layers.6.q_message_gate."
        "forget_gate_proj.base_layer.weight"
    )
    native_retain_lora = (
        "base_model.model.model.language_model.layers.6.q_message_gate."
        "forget_gate_proj.lora_A.default.weight"
    )
    actual_forget_lora = (
        "base_model.model.model.language_model.layers.6.q_message_gate."
        "forget_gate_proj.lora_B.forget.weight"
    )
    attn_retain_lora = (
        "base_model.model.model.language_model.layers.12.self_attn.q_proj."
        "linear.lora_A.default.weight"
    )

    assert extract_peft_adapter_name(native_base) is None
    assert not is_forget_param_name(native_base)
    assert not is_retain_param_name(native_base)

    assert extract_peft_adapter_name(native_retain_lora) == "default"
    assert is_retain_param_name(native_retain_lora)
    assert not is_forget_param_name(native_retain_lora)

    assert extract_peft_adapter_name(actual_forget_lora) == "forget"
    assert is_forget_param_name(actual_forget_lora)
    assert not is_retain_param_name(actual_forget_lora)

    assert is_retain_param_name(attn_retain_lora)
    assert not is_forget_param_name(attn_retain_lora)


def test_collect_dual_params_activation_and_safe_delete_forget(
    make_tiny_inkling: type[nn.Module],
) -> None:
    model = make_tiny_inkling(seed=7)
    retain_params, forget_params = collect_dual_adapter_params(model)
    assert len(retain_params) == 16  # 2 layers * 4 attn projections * (lora_A, lora_B)
    assert len(forget_params) == 32  # (4 layer6 attn + 12 layer6 gate projections) * 2
    assert set(id(p) for p in retain_params).isdisjoint(set(id(p) for p in forget_params))

    # Native base weight on forget_gate_proj must NEVER be collected as forget LoRA.
    gate_base = model.base_model.model.model.language_model.layers["6"].q_message_gate.forget_gate_proj.base_layer.weight
    assert id(gate_base) not in {id(p) for p in forget_params}
    assert id(gate_base) not in {id(p) for p in retain_params}

    activate_retain_only(model)
    assert model.active_adapters == ["default"]
    assert all(p.requires_grad for p in retain_params)
    assert all(not p.requires_grad for p in forget_params)

    activate_forget_only(model)
    assert model.active_adapters == ["forget"]
    assert all(not p.requires_grad for p in retain_params)
    assert all(p.requires_grad for p in forget_params)

    activate_both_adapters(model)
    assert model.active_adapters == ["default", "forget"]

    # Record outputs under retain-only before deleting forget.
    tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    activate_retain_only(model)
    with torch.no_grad():
        logits_before = model(tokens)
    activate_both_adapters(model)

    safe_delete_forget_adapter(model)
    verify_no_forget_adapter(model)

    # Native forget_gate_proj module and base weights remain intact after deletion.
    gate_mod = model.base_model.model.model.language_model.layers["6"].q_message_gate.forget_gate_proj
    assert hasattr(gate_mod, "base_layer")
    assert "forget" not in model.peft_config
    with torch.no_grad():
        logits_after = model(tokens)
    torch.testing.assert_close(logits_after, logits_before)


def test_verify_no_forget_adapter_fails_loudly_on_leaked_key(
    make_tiny_inkling: type[nn.Module],
) -> None:
    model = make_tiny_inkling(seed=9)
    with pytest.raises(RuntimeError, match="still present in peft_config"):
        verify_no_forget_adapter(model)

    # Simulate partial deletion that forgot to remove scaling["forget"].
    layer6_q = model.base_model.model.model.language_model.layers["6"].self_attn.q_proj.linear
    safe_delete_forget_adapter(model)
    layer6_q.scaling["forget"] = 1.0
    with pytest.raises(RuntimeError, match="scaling"):
        verify_no_forget_adapter(model)
