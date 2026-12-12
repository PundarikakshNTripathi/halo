"""Unit tests for linear probes, AUROC, orthogonal control, and Pass 2/3 ablation hook."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from loopgraft.eval.probes import (
    compute_auroc,
    fit_and_eval_linear_probe,
    layer_pass_projection_ablation,
    make_orthogonal_random_direction,
)


def test_compute_auroc_and_linear_probe_generalization() -> None:
    assert compute_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert compute_auroc(np.array([0, 0, 1, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    assert compute_auroc(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3])) is None

    rng = np.random.default_rng(7)
    d = 32
    signal = np.zeros(d, dtype=np.float64)
    signal[3] = 2.0
    signal[11] = -1.5

    x_tr = rng.standard_normal((80, d))
    y_tr = np.array([0] * 40 + [1] * 40, dtype=np.int64)
    x_tr[y_tr == 1] += signal

    x_te = rng.standard_normal((60, d))
    y_te = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    x_te[y_te == 1] += signal

    res = fit_and_eval_linear_probe(x_tr, y_tr, x_te, y_te, n_boot=500, seed=42)
    assert res["test"]["auroc"] > 0.95
    assert res["test"]["ci_low"] > 0.85

    u_probe = res["unit_direction"]
    assert abs(float(np.linalg.norm(u_probe)) - 1.0) < 1e-5
    u_orth = make_orthogonal_random_direction(u_probe, seed=99)
    assert abs(float(np.linalg.norm(u_orth)) - 1.0) < 1e-5
    assert abs(float(np.dot(u_probe, u_orth))) < 1e-5


def test_layer_pass_projection_ablation_pass2_and_3_only() -> None:
    class _LoopBlock(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _LoopModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer17 = _LoopBlock()
            self.recorded: list[torch.Tensor] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.recorded = []
            h = x
            for _ in range(3):
                h = self.layer17(h)
                self.recorded.append(h.clone())
            return h

    model = _LoopModel()
    u = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    x_in = torch.tensor([[[3.0, 2.0, -1.0, 0.5]]], dtype=torch.float32)

    with layer_pass_projection_ablation(model, model.layer17, u, target_passes=(1, 2)) as stats:
        out = model(x_in)

    assert stats["forwards"] == 1
    assert stats["layer_calls"] == 3
    assert stats["ablated_calls"] == 2
    # Pass 1 (index 0) remains untouched; Pass 2 and 3 have component along u[0] zeroed!
    assert float(model.recorded[0][0, 0, 0].item()) == pytest.approx(3.0)
    assert abs(float(model.recorded[1][0, 0, 0].item())) < 1e-6
    assert abs(float(model.recorded[2][0, 0, 0].item())) < 1e-6
    assert abs(float(out[0, 0, 0].item())) < 1e-6
    assert float(out[0, 0, 1].item()) == pytest.approx(2.0)
