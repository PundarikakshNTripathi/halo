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
    build_combined_attn_lora_state,
    collect_dual_adapter_params,
    extract_message_gate_lora_factors,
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


def test_combined_attn_lora_state_and_message_gate_factors_match_dual_forward(
    make_tiny_inkling: type[nn.Module],
) -> None:
    model = make_tiny_inkling(seed=19)
    # Match DualLoRALinear's internal scaling=1.0 for exact forward equivalence check.
    model.peft_config["default"].lora_alpha = 4
    model.peft_config["forget"].lora_alpha = 4

    combined, rank, scaling = build_combined_attn_lora_state(model)
    assert rank == 8
    assert scaling == 1.0
    # Layer 5 (outside loop) has zero-padded forget half; layer 6 (inside loop) stacks default+forget.
    l5_a = combined["base_model.model.model.language_model.layers.5.self_attn.q_proj.linear.lora_A.weight"]
    l5_b = combined["base_model.model.model.language_model.layers.5.self_attn.q_proj.linear.lora_B.weight"]
    assert l5_a.shape[0] == 8 and torch.all(l5_a[4:] == 0.0) and torch.all(l5_b[:, 4:] == 0.0)
    assert not any("_message_gate." in k for k in combined)

    factors = extract_message_gate_lora_factors(model)
    assert len(factors) == 12
    assert {(f[0], f[1], f[2]) for f in factors} == {
        (6, s_idx, kind) for s_idx in range(4) for kind in ("down", "gain", "forget")
    }

    # Build a single-adapter model whose attention uses stacked rank-8 weights and message gates are merged.
    single = make_tiny_inkling(seed=19)
    safe_delete_forget_adapter(single)
    single.peft_config["default"].r = 8
    single.peft_config["default"].lora_alpha = 8
    for name, mod in single.named_modules():
        if hasattr(mod, "lora_A") and "default" in mod.lora_A:
            a_key = f"{name}.lora_A.weight"
            b_key = f"{name}.lora_B.weight"
            if a_key in combined:
                mod.lora_A["default"] = nn.Parameter(combined[a_key].clone())
                mod.lora_B["default"] = nn.Parameter(combined[b_key].clone())

    stream_idx_to_prefix = {0: "q_message_gate", 1: "k_message_gate", 2: "v_message_gate", 3: "mlp_message_gate"}
    kind_to_proj = {"down": "down_proj", "gain": "message_gate_proj", "forget": "forget_gate_proj"}
    with torch.no_grad():
        for layer_idx, stream_idx, kind, a_cpu, b_cpu, scale in factors:
            layer_mod = single.base_model.model.model.language_model.layers[str(layer_idx)]
            proj_mod = getattr(getattr(layer_mod, stream_idx_to_prefix[stream_idx]), kind_to_proj[kind])
            delta = scale * (b_cpu.float() @ a_cpu.float())
            proj_mod.base_layer.weight.add_(delta.to(proj_mod.base_layer.weight.dtype))

    tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    activate_both_adapters(model)
    with torch.no_grad():
        dual_logits = model(tokens)
        single_logits = single(tokens)
    torch.testing.assert_close(single_logits, dual_logits, atol=1e-5, rtol=1e-5)


def test_vllm_controller_helpers_are_picklable_and_preserve_view_aliases(tmp_path, monkeypatch) -> None:
    import pickle

    from loopgraft.graft import vllm_controllers as vc

    # Confirm stdlib pickle works (required for vLLM EngineCore IPC when VLLM_ALLOW_INSECURE_SERIALIZATION=1).
    for fn in (vc.init_loop_controllers, vc.apply_controller_factors, vc.restore_base_controllers):
        assert pickle.loads(pickle.dumps(fn)) is fn

    class _FakeCtrl(nn.Module):
        def __init__(self, down: torch.Tensor, gain: torch.Tensor, forget: torch.Tensor) -> None:
            super().__init__()
            self.down_weight = nn.Parameter(down, requires_grad=False)
            self.gain_weight = nn.Parameter(gain, requires_grad=False)
            self.forget_weight = nn.Parameter(forget, requires_grad=False)

    class _FakeLoopLayer(nn.Module):
        def __init__(self, width: int = 8, rank: int = 4) -> None:
            super().__init__()
            self.register_buffer("controller_down", torch.zeros(4, rank, 2 * width, dtype=torch.bfloat16))
            self.register_buffer("controller_gain_forget", torch.zeros(4, 2 * width, rank, dtype=torch.bfloat16))
            self.controllers = nn.ModuleDict(
                {
                    s: _FakeCtrl(
                        self.controller_down[i],
                        self.controller_gain_forget[i, :width],
                        self.controller_gain_forget[i, width:],
                    )
                    for i, s in enumerate(("attn", "k", "v", "mlp"))
                }
            )

    class _FakeInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList(
                [nn.Identity() for _ in range(6)]
                + [_FakeLoopLayer() for _ in range(12)]
                + [nn.Identity() for _ in range(6)]
            )

    class _FakeVllmModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _FakeInner()

    vllm_model = _FakeVllmModel()
    loop_layers = vc.init_loop_controllers(vllm_model)
    assert loop_layers == list(range(6, 18))

    factors_file = tmp_path / "ctrl_factors.pt"
    monkeypatch.setattr(vc, "CTRL_FACTORS_PATH", str(factors_file))
    a_down = torch.ones(2, 16, dtype=torch.bfloat16)
    b_down = torch.ones(4, 2, dtype=torch.bfloat16)
    a_gain = torch.ones(2, 4, dtype=torch.bfloat16)
    b_gain = torch.full((8, 2), 0.5, dtype=torch.bfloat16)
    a_fgt = torch.ones(2, 4, dtype=torch.bfloat16)
    b_fgt = torch.full((8, 2), -0.25, dtype=torch.bfloat16)
    torch.save(
        [
            (6, 0, "down", a_down, b_down, 2.0),
            (6, 0, "gain", a_gain, b_gain, 2.0),
            (6, 0, "forget", a_fgt, b_fgt, 2.0),
        ],
        factors_file,
    )

    stats = vc.apply_controller_factors(vllm_model)
    assert stats["applied"] == 3
    layer6 = vllm_model.model.layers[6]
    assert float(layer6.controllers["attn"].down_weight[0, 0].item()) == 4.0
    assert float(layer6.controllers["attn"].gain_weight[0, 0].item()) == 2.0
    assert float(layer6.controllers["attn"].forget_weight[0, 0].item()) == -1.0

    vc.restore_base_controllers(vllm_model)
    assert float(layer6.controllers["attn"].down_weight.abs().max().item()) == 0.0
    assert float(layer6.controllers["attn"].gain_weight.abs().max().item()) == 0.0
    assert float(layer6.controllers["attn"].forget_weight.abs().max().item()) == 0.0
