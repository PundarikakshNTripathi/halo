"""Differential CPU tests for SplitMomentAdamW and shared pre-routing gradient clipping."""

from __future__ import annotations

import copy
import math

import pytest
import torch
from torch import nn

from loopgraft.graft.optimizer import (
    SplitMomentAdamW,
    clip_pre_routing_grads_,
    clip_routed_and_pre_routing_grads_,
)


def _reference_adam_closed_form_step(
    param: torch.Tensor,
    grad_m: torch.Tensor,
    grad_v: torch.Tensor,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    wd: float,
    step: int,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    exp_avg_new = beta1 * exp_avg + (1.0 - beta1) * grad_m.float()
    exp_avg_sq_new = beta2 * exp_avg_sq + (1.0 - beta2) * (grad_v.float() ** 2)
    bc1 = 1.0 - beta1**step
    bc2 = 1.0 - beta2**step
    denom = exp_avg_sq_new.sqrt() / math.sqrt(bc2) + eps
    p_next = param.float() * (1.0 - lr * wd) - (lr / bc1) * (exp_avg_new / denom)
    return p_next, exp_avg_new, exp_avg_sq_new


def test_split_moment_matches_standard_adamw_when_pre_equals_grad() -> None:
    torch.manual_seed(0)
    p_ref = nn.Parameter(torch.randn(6, 5))
    p_split = nn.Parameter(p_ref.detach().clone())

    opt_ref = torch.optim.AdamW([p_ref], lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
    opt_split = SplitMomentAdamW(
        [{"params": [p_split], "graft_role": "retain"}],
        lr=3e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.05,
    )

    for _ in range(5):
        g = torch.randn_like(p_ref)
        p_ref.grad = g.clone()
        p_split.grad = g.clone()
        p_split._pre_routing_grad = g.clone()
        opt_ref.step()
        opt_split.set_window({"retain": 1.0}, {"retain": True})
        opt_split.step()
        opt_ref.zero_grad()
        opt_split.zero_grad()
        assert getattr(p_split, "_pre_routing_grad", "SENTINEL") is None

    torch.testing.assert_close(p_split, p_ref, atol=1e-7, rtol=1e-7)


def test_split_moment_tracks_distinct_m_and_scaled_v_and_participation_c() -> None:
    p1 = nn.Parameter(torch.tensor([2.0, -3.0]))
    p2 = nn.Parameter(p1.detach().clone())

    grad_m = torch.tensor([0.4, -0.8])
    grad_v = torch.tensor([1.2, 0.6])

    opt1 = SplitMomentAdamW(
        [{"params": [p1], "graft_role": "forget"}],
        lr=1e-2,
        betas=(0.9, 0.99),
        eps=1e-12,
        weight_decay=0.0,
    )
    opt2 = SplitMomentAdamW(
        [{"params": [p2], "graft_role": "forget"}],
        lr=1e-2,
        betas=(0.9, 0.99),
        eps=1e-12,
        weight_decay=0.0,
    )

    p1.grad = grad_m.clone()
    p1._pre_routing_grad = grad_v.clone()
    opt1.set_window({"forget": 1.0}, {"forget": True})
    opt1.step()

    p2.grad = grad_m.clone()
    p2._pre_routing_grad = grad_v.clone()
    opt2.set_window({"forget": 2.0}, {"forget": True})
    opt2.step()

    expected_p1, _, _ = _reference_adam_closed_form_step(
        torch.tensor([2.0, -3.0]),
        grad_m,
        grad_v,
        lr=1e-2,
        beta1=0.9,
        beta2=0.99,
        eps=1e-12,
        wd=0.0,
        step=1,
        exp_avg=torch.zeros(2),
        exp_avg_sq=torch.zeros(2),
    )
    expected_p2, _, _ = _reference_adam_closed_form_step(
        torch.tensor([2.0, -3.0]),
        grad_m,
        grad_v * 2.0,
        lr=1e-2,
        beta1=0.9,
        beta2=0.99,
        eps=1e-12,
        wd=0.0,
        step=1,
        exp_avg=torch.zeros(2),
        exp_avg_sq=torch.zeros(2),
    )
    torch.testing.assert_close(p1, expected_p1, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(p2, expected_p2, atol=1e-7, rtol=1e-7)

    # Doubling participation c doubles sqrt(v) -> step magnitude is halved when eps is negligible.
    delta1 = (p1 - torch.tensor([2.0, -3.0])).abs()
    delta2 = (p2 - torch.tensor([2.0, -3.0])).abs()
    torch.testing.assert_close(delta1 / delta2, torch.full_like(delta1, 2.0), atol=1e-4, rtol=1e-4)


def test_inactive_window_freezes_forget_completely_including_weight_decay() -> None:
    p_r = nn.Parameter(torch.tensor([1.0, -2.0]))
    p_f = nn.Parameter(torch.tensor([3.0, -4.0]))

    opt = SplitMomentAdamW(
        [
            {"params": [p_r], "graft_role": "retain"},
            {"params": [p_f], "graft_role": "forget"},
        ],
        lr=1e-2,
        weight_decay=0.25,
    )

    # Warm one active step so state exists on both groups.
    p_r.grad = torch.tensor([0.5, -0.5])
    p_r._pre_routing_grad = torch.tensor([0.5, -0.5])
    p_f.grad = torch.tensor([0.3, 0.7])
    p_f._pre_routing_grad = torch.tensor([0.3, 0.7])
    opt.set_window({"retain": 1.0, "forget": 1.0}, {"retain": True, "forget": True})
    opt.step()
    opt.zero_grad()

    saved_f = p_f.detach().clone()
    saved_state_f = copy.deepcopy(opt.state[p_f])

    # Anchor-only window: retain updates, forget frozen (even if spurious .grad were attached).
    p_r.grad = torch.tensor([0.2, 0.1])
    p_r._pre_routing_grad = torch.tensor([0.2, 0.1])
    p_f.grad = torch.tensor([9.9, -9.9])
    opt.set_window({"retain": 1.0, "forget": 1.0}, {"retain": True, "forget": False})
    opt.step()

    assert torch.equal(p_f, saved_f)
    assert torch.equal(opt.state[p_f]["step"], saved_state_f["step"])
    assert torch.equal(opt.state[p_f]["exp_avg"], saved_state_f["exp_avg"])
    assert torch.equal(opt.state[p_f]["exp_avg_sq"], saved_state_f["exp_avg_sq"])


def test_all_flagged_retain_updates_v_with_zero_parameter_step() -> None:
    p_r = nn.Parameter(torch.tensor([1.5, -2.5]))
    opt = SplitMomentAdamW([{"params": [p_r], "graft_role": "retain"}], lr=1e-2, weight_decay=0.0)

    p_r.grad = torch.zeros_like(p_r)
    p_r._pre_routing_grad = torch.tensor([2.0, -3.0])
    opt.set_window({"retain": 1.0}, {"retain": True})
    opt.step()

    assert torch.equal(p_r, torch.tensor([1.5, -2.5]))
    assert torch.equal(opt.state[p_r]["exp_avg"], torch.zeros_like(p_r))
    assert torch.all(opt.state[p_r]["exp_avg_sq"] > 0.0)


def test_shared_clip_scales_routed_and_pre_routing_identically() -> None:
    p_a = nn.Parameter(torch.ones(4))
    p_b = nn.Parameter(torch.ones(4))
    p_a.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])  # norm = 5
    p_a._pre_routing_grad = torch.tensor([1.0, -2.0, 0.5, 0.5])
    p_b.grad = torch.tensor([0.0, 0.0, 0.0, 0.0])
    p_b._pre_routing_grad = torch.tensor([2.0, 2.0, 2.0, 2.0])

    orig_pre_a = p_a._pre_routing_grad.clone()
    orig_pre_b = p_b._pre_routing_grad.clone()
    groups = [{"params": [p_a], "graft_role": "retain"}, {"params": [p_b], "graft_role": "forget"}]

    total_norm, clip_coef = clip_routed_and_pre_routing_grads_(groups, max_norm=1.0)
    expected_coef = 1.0 / (5.0 + 1e-6)
    assert total_norm == pytest.approx(5.0)
    assert clip_coef == pytest.approx(expected_coef)
    torch.testing.assert_close(p_a.grad, torch.tensor([3.0, 4.0, 0.0, 0.0]) * expected_coef)
    torch.testing.assert_close(p_a._pre_routing_grad, orig_pre_a * expected_coef)
    torch.testing.assert_close(p_b._pre_routing_grad, orig_pre_b * expected_coef)

    # No-op when total_norm <= max_norm
    assert clip_pre_routing_grads_(groups, max_norm=10.0, total_norm=2.0) is None


def test_bf16_kappa2_step_ratio_and_fail_loud_guards() -> None:
    # 1. Fail loudly if _pre_routing_grad is missing on a GRAFT parameter group
    p = nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = SplitMomentAdamW([{"params": [p], "graft_role": "forget"}], lr=1e-3)
    p.grad = torch.tensor([0.5, 0.5])
    with pytest.raises(RuntimeError, match="missing _pre_routing_grad"):
        opt.step()

    # 2. Refuse fused/foreach/amsgrad/maximize and bad roles/policies
    with pytest.raises(ValueError, match="forbids"):
        SplitMomentAdamW([p], fused=True)
    with pytest.raises(ValueError, match="forbids"):
        SplitMomentAdamW([p], foreach=True)
    with pytest.raises(ValueError, match="Invalid graft_role"):
        SplitMomentAdamW([{"params": [p], "graft_role": "bad"}])
    with pytest.raises(ValueError, match="Invalid step_policy"):
        opt.set_window({}, {}, step_policy="drop")

    # 3. BF16 fp32-state stability with forget_scale=2.0 vs baseline 1.0 stays in [1.8, 2.2]
    # Use lr=0.05 so BF16 weight steps span dozens of mantissa quanta near 0.5.
    p_base = nn.Parameter(torch.full((64,), 0.5, dtype=torch.bfloat16))
    p_k2 = nn.Parameter(torch.full((64,), 0.5, dtype=torch.bfloat16))
    opt_base = SplitMomentAdamW([{"params": [p_base], "graft_role": "forget"}], lr=0.05, eps=1e-8)
    opt_k2 = SplitMomentAdamW([{"params": [p_k2], "graft_role": "forget"}], lr=0.05, eps=1e-8)

    g_nat = torch.full((64,), 0.25, dtype=torch.bfloat16)
    p_base.grad = g_nat.clone()
    p_base._pre_routing_grad = g_nat.clone()
    opt_base.step()

    p_k2.grad = (g_nat.float() * 2.0).to(torch.bfloat16)
    p_k2._pre_routing_grad = g_nat.clone()
    opt_k2.step()

    assert opt_k2.state[p_k2]["exp_avg"].dtype == torch.float32
    assert opt_k2.state[p_k2]["exp_avg_sq"].dtype == torch.float32
    delta_base = float((0.5 - p_base.detach().float()).mean())
    delta_k2 = float((0.5 - p_k2.detach().float()).mean())
    ratio = delta_k2 / delta_base
    assert 1.8 <= ratio <= 2.2


def test_w_max_clamp_and_gate_policies() -> None:
    p_clamp = nn.Parameter(torch.tensor([1.0, 1.0]))
    opt_clamp = SplitMomentAdamW(
        [{"params": [p_clamp], "graft_role": "forget"}],
        lr=1.0,
        eps=1e-8,
        weight_decay=0.0,
    )
    # m_hat = 10.0, sqrt(v_hat) = 0.01 -> unconstrained ratio ~= 1000 >> w_max=2.0
    p_clamp.grad = torch.tensor([10.0, -10.0])
    p_clamp._pre_routing_grad = torch.tensor([0.01, 0.01])
    opt_clamp.set_window(
        {"forget": 1.0}, {"forget": True}, w_max=2.0, step_policy="clamp", record_diagnostics=True
    )
    opt_clamp.step()
    torch.testing.assert_close(p_clamp, torch.tensor([-1.0, 3.0]), atol=1e-5, rtol=1e-5)
    assert opt_clamp.last_step_diagnostics["n_clamped"] == 2
    assert not opt_clamp.last_step_diagnostics["gate_skipped"]

    p_gate = nn.Parameter(torch.tensor([1.0, 1.0]))
    opt_gate = SplitMomentAdamW(
        [{"params": [p_gate], "graft_role": "forget"}],
        lr=1.0,
        eps=1e-8,
        weight_decay=0.0,
    )
    p_gate.grad = torch.tensor([10.0, -10.0])
    p_gate._pre_routing_grad = torch.tensor([0.01, 0.01])
    opt_gate.set_window({"forget": 1.0}, {"forget": True}, w_max=2.0, step_policy="gate")
    opt_gate.step()
    assert opt_gate.last_step_diagnostics["gate_skipped"] is True
    assert torch.equal(p_gate, torch.tensor([1.0, 1.0]))


def test_split_moment_load_state_dict_preserves_fp32_moments_on_bf16() -> None:
    p = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
    opt1 = SplitMomentAdamW([{"params": [p], "graft_role": "retain"}], lr=1e-4)
    p.grad = torch.randn_like(p)
    p._pre_routing_grad = torch.randn_like(p)
    opt1.set_window({"retain": 1.0}, {"retain": True})
    opt1.step()

    sd = copy.deepcopy(opt1.state_dict())
    opt2 = SplitMomentAdamW([{"params": [p], "graft_role": "retain"}], lr=1e-4)
    opt2.load_state_dict(sd)

    st = next(iter(opt2.state.values()))
    assert st["step"].dtype == torch.float32
    assert st["exp_avg"].dtype == torch.float32
    assert st["exp_avg_sq"].dtype == torch.float32

    p.grad = torch.randn_like(p)
    p._pre_routing_grad = torch.randn_like(p)
    opt2.set_window({"retain": 1.0}, {"retain": True})
    opt2.step()
    assert float(next(iter(opt2.state.values()))["step"].item()) == 2.0
