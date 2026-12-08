"""Shared CPU fixtures for LoopGRAFT differential and invariance tests."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class DummyAdapterCfg:
    r: int = 4
    lora_alpha: int = 8
    target_modules: str = ""


class DualLoRALinear(nn.Module):
    """Minimal PEFT-compatible dual-adapter linear layer (base + default + forget LoRA)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        has_retain: bool = True,
        has_forget: bool = False,
        rank: int = 4,
        dtype: torch.dtype = torch.float32,
        init_scale: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=False, dtype=dtype)
        self.base_layer.weight.requires_grad_(False)
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.scaling: dict[str, float] = {}
        self.active_adapter: list[str] = []
        self.disable_adapters = False

        if has_retain:
            self._add_adapter("default", in_features, out_features, rank, dtype, init_scale)
        if has_forget:
            self._add_adapter("forget", in_features, out_features, rank, dtype, init_scale)
        self.set_active([name for name in ("default", "forget") if name in self.lora_A])

    def _add_adapter(
        self,
        name: str,
        in_features: int,
        out_features: int,
        rank: int,
        dtype: torch.dtype,
        init_scale: float,
    ) -> None:
        a = nn.Parameter(torch.randn(rank, in_features, dtype=dtype) * init_scale)
        b = nn.Parameter(torch.randn(out_features, rank, dtype=dtype) * init_scale)
        self.lora_A[name] = a
        self.lora_B[name] = b
        self.scaling[name] = 1.0

    def set_active(self, active: list[str]) -> None:
        self.active_adapter = [a for a in active if a in self.lora_A]
        for name in self.lora_A:
            enabled = name in self.active_adapter
            self.lora_A[name].requires_grad_(enabled)
            self.lora_B[name].requires_grad_(enabled)

    def remove_adapter(self, name: str) -> None:
        if name in self.lora_A:
            del self.lora_A[name]
        if name in self.lora_B:
            del self.lora_B[name]
        self.scaling.pop(name, None)
        if name in self.active_adapter:
            self.set_active([a for a in self.active_adapter if a != name])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.disable_adapters:
            return out
        for name in self.active_adapter:
            if name not in self.lora_A:
                continue
            delta = F.linear(F.linear(x, self.lora_A[name]), self.lora_B[name])
            out = out + self.scaling[name] * delta
        return out


class SyntheticInklingLayerBlock(nn.Module):
    """Minimal layer exposing Inkling-2-Mini attention `.linear` and `*_message_gate` paths."""

    def __init__(
        self,
        hidden_size: int,
        *,
        layer_idx: int,
        has_forget_on_attn: bool,
        has_message_gates: bool,
        has_forget_on_gates: bool,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = nn.Module()
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj_mod = nn.Module()
            proj_mod.linear = DualLoRALinear(
                hidden_size,
                hidden_size,
                has_retain=True,
                has_forget=has_forget_on_attn,
                dtype=dtype,
            )
            setattr(self.self_attn, proj, proj_mod)

        if has_message_gates:
            for gate_prefix in (
                "q_message_gate",
                "k_message_gate",
                "v_message_gate",
                "mlp_message_gate",
            ):
                gate_mod = nn.Module()
                # Inkling native forget_gate_proj must survive delete_adapter("forget") untouched!
                gate_mod.down_proj = DualLoRALinear(
                    hidden_size,
                    hidden_size,
                    has_retain=False,
                    has_forget=has_forget_on_gates,
                    dtype=dtype,
                )
                gate_mod.forget_gate_proj = DualLoRALinear(
                    hidden_size,
                    hidden_size,
                    has_retain=False,
                    has_forget=has_forget_on_gates,
                    dtype=dtype,
                )
                gate_mod.message_gate_proj = DualLoRALinear(
                    hidden_size,
                    hidden_size,
                    has_retain=False,
                    has_forget=has_forget_on_gates,
                    dtype=dtype,
                )
                setattr(self, gate_prefix, gate_mod)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        q = self.self_attn.q_proj.linear(h)
        k = self.self_attn.k_proj.linear(h)
        v = self.self_attn.v_proj.linear(h)
        out = self.self_attn.o_proj.linear(torch.tanh(q + k) * 0.25 + v * 0.5)
        if hasattr(self, "q_message_gate"):
            for gate_prefix in (
                "q_message_gate",
                "k_message_gate",
                "v_message_gate",
                "mlp_message_gate",
            ):
                gate_mod = getattr(self, gate_prefix)
                msg = torch.sigmoid(gate_mod.forget_gate_proj(out)) * gate_mod.message_gate_proj(out)
                out = out + gate_mod.down_proj(msg) * 0.1
        return h + out * 0.3


class TinyLoopedInklingModel(nn.Module):
    """CPU dual-LoRA causal LM matching Inkling-2-Mini adapter paths and looped checkpointing."""

    def __init__(
        self,
        vocab_size: int = 32,
        hidden_size: int = 16,
        *,
        num_loops: int = 1,
        use_checkpoint: bool = False,
        checkpoint_reentrant: bool = False,
        dtype: torch.dtype = torch.float32,
        seed: int = 42,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_loops = num_loops
        self.use_checkpoint = use_checkpoint
        self.checkpoint_reentrant = checkpoint_reentrant

        self.embed = nn.Embedding(vocab_size, hidden_size, dtype=dtype)
        self.embed.weight.requires_grad_(False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, dtype=dtype)
        self.lm_head.weight.requires_grad_(False)

        # Build representative Inkling module hierarchy: layer 5 (outside loop),
        # layer 6 (inside loop 6..17 with message gates), vision_tower, and experts.
        language_model = nn.Module()
        layers = nn.ModuleDict(
            {
                "5": SyntheticInklingLayerBlock(
                    hidden_size,
                    layer_idx=5,
                    has_forget_on_attn=False,
                    has_message_gates=False,
                    has_forget_on_gates=False,
                    dtype=dtype,
                ),
                "6": SyntheticInklingLayerBlock(
                    hidden_size,
                    layer_idx=6,
                    has_forget_on_attn=True,
                    has_message_gates=True,
                    has_forget_on_gates=True,
                    dtype=dtype,
                ),
            }
        )
        language_model.layers = layers

        model_inner = nn.Module()
        model_inner.language_model = language_model
        model_inner.vision_tower = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        model_inner.vision_tower.weight.requires_grad_(False)
        model_inner.experts = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        model_inner.experts.weight.requires_grad_(False)

        self.base_model = nn.Module()
        self.base_model.model = nn.Module()
        self.base_model.model.model = model_inner

        self.peft_config: dict[str, DummyAdapterCfg] = {
            "default": DummyAdapterCfg(target_modules="retain"),
            "forget": DummyAdapterCfg(target_modules="forget"),
        }
        self.active_adapters: list[str] = ["default", "forget"]

    def _dual_layers(self) -> list[DualLoRALinear]:
        return [m for m in self.modules() if isinstance(m, DualLoRALinear)]

    def set_adapter(self, adapter_name: str | list[str]) -> None:
        names = [adapter_name] if isinstance(adapter_name, str) else list(adapter_name)
        for name in names:
            if name not in self.peft_config:
                raise ValueError(f"Adapter {name!r} not in peft_config={list(self.peft_config)}")
        self.active_adapters = names
        for layer in self._dual_layers():
            layer.set_active(names)

    def delete_adapter(self, adapter_name: str) -> None:
        if adapter_name not in self.peft_config:
            raise ValueError(f"Adapter {adapter_name!r} does not exist")
        for layer in self._dual_layers():
            layer.remove_adapter(adapter_name)
        self.peft_config.pop(adapter_name, None)
        if adapter_name in self.active_adapters:
            self.set_adapter([a for a in self.active_adapters if a != adapter_name])

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        layers = self._dual_layers()
        prev = [layer.disable_adapters for layer in layers]
        for layer in layers:
            layer.disable_adapters = True
        try:
            yield
        finally:
            for layer, flag in zip(layers, prev):
                layer.disable_adapters = flag

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.embed(input_ids)
        if attention_mask is not None:
            h = h * attention_mask.to(dtype=h.dtype).unsqueeze(-1)
        layer5 = self.base_model.model.model.language_model.layers["5"]
        layer6 = self.base_model.model.model.language_model.layers["6"]
        h = layer5(h)
        for _ in range(self.num_loops):
            if self.use_checkpoint:
                h = checkpoint(layer6, h, use_reentrant=self.checkpoint_reentrant)
            else:
                h = layer6(h)
        return self.lm_head(h)


@pytest.fixture
def make_tiny_inkling() -> type[TinyLoopedInklingModel]:
    return TinyLoopedInklingModel
