"""Differential CPU tests for GraftOfflineGRPOTrainer, collator, routing, KL, and loop checkpointing."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from torch import nn

from loopgraft.graft.adapters import (
    activate_both_adapters,
    activate_forget_only,
    activate_retain_only,
    collect_dual_adapter_params,
    safe_delete_forget_adapter,
    verify_no_forget_adapter,
)
from loopgraft.graft.collator import (
    GraftOfflineGRPODataCollatorWithPadding,
    build_graft_tokenized_rows,
)
from loopgraft.graft.optimizer import SplitMomentAdamW
from loopgraft.graft.trainer import (
    GraftConfig,
    GraftOfflineGRPOTrainer,
    _compute_completion_logps_standalone,
    _offline_loss,
    _offline_loss_normalizer,
    _offline_token_objective,
    register_capture_scale_hooks,
)


@dataclass
class DummyOfflineArgs:
    learning_rate: float = 1e-2
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    kl_beta: float = 0.0
    loss_type: str = "dapo"
    pg_formulation: str = "log_prob"
    min_log_prob: float | None = None
    max_completion_length: int | None = 16
    max_grad_norm: float | None = 1.0


def _clone_state_tensors(params: list[nn.Parameter]) -> list[torch.Tensor]:
    return [p.detach().clone() for p in params]


def _make_synthetic_batch(
    *,
    is_flagged: list[bool],
    is_anchor: list[bool],
    advantages: list[float] | None = None,
    group_size: int = 2,
    prompt_len: int = 3,
    comp_len: int = 4,
    seed: int = 123,
    with_ref_logps: bool = False,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    n = len(is_flagged)
    prompt_ids = torch.randint(1, 20, (n, prompt_len), generator=gen)
    prompt_mask = torch.ones_like(prompt_ids)
    comp_ids = torch.randint(1, 20, (n, comp_len), generator=gen)
    comp_mask = torch.ones_like(comp_ids)
    # Vary effective completion length to verify token-count DAPO weighting non-trivially.
    for row in range(n):
        if row % 2 == 1 and comp_len >= 2:
            comp_mask[row, -1] = 0

    adv = (
        torch.tensor(advantages, dtype=torch.float32)
        if advantages is not None
        else torch.tensor([((-1.0) ** i) * (0.4 + 0.1 * i) for i in range(n)], dtype=torch.float32)
    )
    batch: dict[str, torch.Tensor] = {
        "prompt_input_ids": prompt_ids,
        "prompt_attention_mask": prompt_mask,
        "completion_input_ids": comp_ids,
        "completion_attention_mask": comp_mask,
        "group_id": torch.arange(n, dtype=torch.long) // group_size,
        "group_size": torch.full((n,), group_size, dtype=torch.long),
        "advantage": adv,
        "is_flagged": torch.tensor(is_flagged, dtype=torch.bool),
        "is_anchor": torch.tensor(is_anchor, dtype=torch.bool),
    }
    if with_ref_logps:
        batch["ref_per_token_logps"] = -torch.rand(n, comp_len, generator=gen) - 0.5
    return batch


def _slice_batch(batch: dict[str, torch.Tensor], idx: list[int]) -> dict[str, torch.Tensor]:
    idx_t = torch.tensor(idx, dtype=torch.long)
    return {k: v.index_select(0, idx_t) for k, v in batch.items()}


def _oracle_grads(
    model: nn.Module,
    sub_batch: dict[str, torch.Tensor],
    normalizer: torch.Tensor,
    *,
    adapter_mode: str,
    kl_beta: float = 0.0,
) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
    """Compute clean unhooked natural gradients for retain and forget parameters."""
    retain_params, forget_params = collect_dual_adapter_params(model)
    for p in (*retain_params, *forget_params):
        p.grad = None

    ref_logps = None
    if kl_beta != 0.0:
        with torch.no_grad(), model.disable_adapter():
            ref_logps = _compute_completion_logps_standalone(model, sub_batch).detach()

    if adapter_mode == "both":
        activate_both_adapters(model)
    elif adapter_mode == "retain":
        activate_retain_only(model)
    elif adapter_mode == "forget":
        activate_forget_only(model)

    try:
        logps = _compute_completion_logps_standalone(model, sub_batch)
        tok_loss = _offline_token_objective(
            logps,
            sub_batch["advantage"],
            beta=kl_beta,
            ref_token_logps=ref_logps,
        )
        loss = _offline_loss(
            tok_loss,
            sub_batch["completion_attention_mask"],
            sub_batch["group_size"],
            loss_type="dapo",
            normalizer=normalizer,
        )
        loss.backward()
        r_grads = [None if p.grad is None else p.grad.detach().clone() for p in retain_params]
        f_grads = [None if p.grad is None else p.grad.detach().clone() for p in forget_params]
        for p in (*retain_params, *forget_params):
            p.grad = None
        return r_grads, f_grads
    finally:
        activate_both_adapters(model)


def test_collator_preserves_graft_columns_and_rejects_anchor_flagged() -> None:
    groups = [
        {
            "group_id": 0,
            "prompt_input_ids": [1, 2, 3],
            "completions_input_ids": [[4, 5], [6, 7, 8]],
            "rewards": [1.0, 0.0],
            "wc_scores": [0.75, 1.0],  # 0.75 corresponds to 1/4 checklist trigger
            "is_anchor": False,
        },
        {
            "group_id": 1,
            "prompt_input_ids": [9, 10],
            "completions_input_ids": [[11], [12, 13]],
            "rewards": [0.8, 0.2],
            "is_anchor": True,
        },
    ]
    rows, stats = build_graft_tokenized_rows(groups)
    assert stats["num_groups"] == 2
    assert stats["flagged_rows"] == 1
    assert [r["is_flagged"] for r in rows] == [True, False, False, False]
    assert [r["is_anchor"] for r in rows] == [False, False, True, True]

    collator = GraftOfflineGRPODataCollatorWithPadding(pad_token_id=0)
    batch = collator(rows)
    assert batch["prompt_input_ids"].shape == (4, 3)
    # Prompts are left-padded (short anchor prompt starts with 0).
    assert batch["prompt_input_ids"][2].tolist() == [0, 9, 10]
    assert batch["completion_input_ids"].shape == (4, 3)
    assert batch["is_flagged"].tolist() == [True, False, False, False]
    assert batch["is_anchor"].tolist() == [False, False, True, True]

    bad_row = {**rows[0], "is_anchor": True, "is_flagged": True}
    with pytest.raises(ValueError, match="is_anchor=True and is_flagged=True"):
        collator([bad_row])


def test_joint_three_subbatch_routing_matches_natural_grad_and_scales(
    make_tiny_inkling: type[nn.Module],
) -> None:
    model = make_tiny_inkling(seed=11)
    retain_params, forget_params = collect_dual_adapter_params(model)
    args = DummyOfflineArgs(kl_beta=0.05)
    trainer = GraftOfflineGRPOTrainer(
        model=model,
        args=args,
        graft_config=GraftConfig(graft_mode="joint", forget_scale=2.0, retain_scale_on_flagged=0.0),
    )
    opt = trainer.create_optimizer()
    assert isinstance(opt, SplitMomentAdamW)

    batch = _make_synthetic_batch(
        is_flagged=[False, False, True, True, False, False],  # 2 B_U, 2 B_F, 2 B_A
        is_anchor=[False, False, False, False, True, True],
        seed=5,
    )
    norm_all = _offline_loss_normalizer(
        batch["completion_attention_mask"], batch["group_size"], loss_type="dapo"
    )
    norm_target = _offline_loss_normalizer(
        batch["completion_attention_mask"][:4], batch["group_size"][:4], loss_type="dapo"
    )

    oracle_r_u, oracle_f_u = _oracle_grads(
        model, _slice_batch(batch, [0, 1]), norm_all, adapter_mode="both", kl_beta=0.05
    )
    oracle_r_f, oracle_f_f = _oracle_grads(
        model, _slice_batch(batch, [2, 3]), norm_all, adapter_mode="both", kl_beta=0.05
    )
    oracle_r_a, _ = _oracle_grads(
        model, _slice_batch(batch, [4, 5]), norm_all, adapter_mode="retain", kl_beta=0.05
    )

    trainer._get_num_items_in_batch([batch], device=torch.device("cpu"))
    assert float(trainer._current_step_normalizer.item()) == pytest.approx(float(norm_all.item()))
    trainer.training_step(model, batch)

    # Model exits training_step with dual adapters restored.
    assert model.active_adapters == ["default", "forget"]

    # Check retain natural & routed gradients:
    #   _pre_routing_grad == g_U + g_F + g_A
    #   .grad             == g_U + 0.0*g_F + g_A
    for p, gu, gf, ga in zip(retain_params, oracle_r_u, oracle_r_f, oracle_r_a, strict=True):
        assert gu is not None and gf is not None and ga is not None
        torch.testing.assert_close(p._pre_routing_grad, gu + gf + ga, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(p.grad, gu + ga, atol=1e-6, rtol=1e-6)

    # Check forget natural & routed gradients:
    #   _pre_routing_grad == g_U + g_F    (B_A does NOT touch forget!)
    #   .grad             == g_U + 2*g_F
    for p, gu, gf in zip(forget_params, oracle_f_u, oracle_f_f, strict=True):
        assert gu is not None and gf is not None
        torch.testing.assert_close(p._pre_routing_grad, gu + gf, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(p.grad, gu + 2.0 * gf, atol=1e-6, rtol=1e-6)

    # Participation c_F == N_all / N_target
    participation, active = trainer.compute_window_participation()
    assert active == {"retain": True, "forget": True}
    assert participation["retain"] == pytest.approx(1.0)
    assert participation["forget"] == pytest.approx(float(norm_all / norm_target), rel=1e-6)


def test_flagged_only_microbatch_zeros_retain_and_scales_forget_2x(
    make_tiny_inkling: type[nn.Module],
) -> None:
    model = make_tiny_inkling(seed=17)
    retain_params, forget_params = collect_dual_adapter_params(model)
    trainer = GraftOfflineGRPOTrainer(
        model=model,
        args=DummyOfflineArgs(kl_beta=0.0),
        graft_config=GraftConfig(graft_mode="joint", forget_scale=2.0, retain_scale_on_flagged=0.0),
    )

    batch = _make_synthetic_batch(
        is_flagged=[True, True],
        is_anchor=[False, False],
        seed=9,
    )
    norm_all = _offline_loss_normalizer(
        batch["completion_attention_mask"], batch["group_size"], loss_type="dapo"
    )
    oracle_r_f, oracle_f_f = _oracle_grads(model, batch, norm_all, adapter_mode="both")

    trainer._get_num_items_in_batch([batch], device=torch.device("cpu"))
    trainer.training_step(model, batch)

    for p, gr in zip(retain_params, oracle_r_f, strict=True):
        assert gr is not None
        assert torch.all(p.grad == 0.0)
        torch.testing.assert_close(p._pre_routing_grad, gr, atol=1e-6, rtol=1e-6)

    for p, gf in zip(forget_params, oracle_f_f, strict=True):
        assert gf is not None
        torch.testing.assert_close(p.grad, 2.0 * gf, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(p._pre_routing_grad, gf, atol=1e-6, rtol=1e-6)


def test_all_anchor_window_runs_default_only_and_freezes_forget_bitwise(
    make_tiny_inkling: type[nn.Module],
) -> None:
    model = make_tiny_inkling(seed=21)
    retain_params, forget_params = collect_dual_adapter_params(model)
    trainer = GraftOfflineGRPOTrainer(
        model=model,
        args=DummyOfflineArgs(weight_decay=0.1),
        graft_config=GraftConfig(graft_mode="joint", max_grad_norm=None),
    )
    trainer.create_optimizer()

    anchor_batch = _make_synthetic_batch(
        is_flagged=[False, False, False, False],
        is_anchor=[True, True, True, True],
        seed=15,
    )
    saved_forget = _clone_state_tensors(forget_params)
    saved_retain = _clone_state_tensors(retain_params)

    trainer.step_window([anchor_batch], max_grad_norm=None)

    assert any(not torch.equal(p, prev) for p, prev in zip(retain_params, saved_retain, strict=True))
    for p, prev in zip(forget_params, saved_forget, strict=True):
        assert torch.equal(p, prev)
        assert p.grad is None
        assert getattr(p, "_pre_routing_grad", None) is None


@pytest.mark.parametrize("loss_type", ["dapo", "grpo"])
@pytest.mark.parametrize("n_microbatches", [2, 4])
def test_gradient_accumulation_invariance_matches_single_full_batch(
    make_tiny_inkling: type[nn.Module],
    loss_type: str,
    n_microbatches: int,
) -> None:
    model_single = make_tiny_inkling(seed=31, dtype=torch.float64)
    model_accum = make_tiny_inkling(seed=31, dtype=torch.float64)

    args = DummyOfflineArgs(loss_type=loss_type, kl_beta=0.02, weight_decay=0.01)
    cfg = GraftConfig(graft_mode="joint", max_grad_norm=1.0)
    trainer_single = GraftOfflineGRPOTrainer(model=model_single, args=args, graft_config=cfg)
    trainer_accum = GraftOfflineGRPOTrainer(model=model_accum, args=args, graft_config=cfg)
    trainer_single.create_optimizer()
    trainer_accum.create_optimizer()

    full_batch = _make_synthetic_batch(
        is_flagged=[False, True, False, False, True, False, False, True],
        is_anchor=[False, False, True, True, False, False, False, False],
        seed=77,
        with_ref_logps=True,
    )
    chunk = 8 // n_microbatches
    microbatches = [
        _slice_batch(full_batch, list(range(i * chunk, (i + 1) * chunk)))
        for i in range(n_microbatches)
    ]

    trainer_single._get_num_items_in_batch([full_batch], device=torch.device("cpu"))
    trainer_single.training_step(model_single, full_batch)
    trainer_single.finalize_step_gradients_and_window(max_grad_norm=1.0)

    trainer_accum._get_num_items_in_batch(microbatches, device=torch.device("cpu"))
    for mb in microbatches:
        trainer_accum.training_step(model_accum, mb)
    trainer_accum.finalize_step_gradients_and_window(max_grad_norm=1.0)

    r1, f1 = collect_dual_adapter_params(model_single)
    r2, f2 = collect_dual_adapter_params(model_accum)
    for p1, p2 in zip(r1 + f1, r2 + f2, strict=True):
        torch.testing.assert_close(p2.grad, p1.grad, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(
            p2._pre_routing_grad, p1._pre_routing_grad, atol=1e-10, rtol=1e-10
        )

    trainer_single.optimizer.step()
    trainer_accum.optimizer.step()
    for p1, p2 in zip(r1 + f1, r2 + f2, strict=True):
        torch.testing.assert_close(p2, p1, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("mode", ["retain", "forget", "penalty", "standard"])
def test_ablation_and_baseline_modes_step_cleanly(
    make_tiny_inkling: type[nn.Module],
    mode: str,
) -> None:
    model = make_tiny_inkling(seed=45)
    retain_params, forget_params = collect_dual_adapter_params(model)
    trainer = GraftOfflineGRPOTrainer(
        model=model,
        args=DummyOfflineArgs(kl_beta=0.01, weight_decay=0.05),
        graft_config=GraftConfig(graft_mode=mode, penalty_lambda=1.0, max_grad_norm=None),
    )

    batch = _make_synthetic_batch(
        is_flagged=[False, True, False, False],
        is_anchor=[False, False, True, True],
        seed=88,
    )
    saved_r = _clone_state_tensors(retain_params)
    saved_f = _clone_state_tensors(forget_params)

    trainer.step_window([batch], max_grad_norm=None)

    r_changed = any(not torch.equal(p, s) for p, s in zip(retain_params, saved_r, strict=True))
    f_changed = any(not torch.equal(p, s) for p, s in zip(forget_params, saved_f, strict=True))
    if mode == "forget":
        assert not r_changed
        assert f_changed
    else:
        assert r_changed
        assert not f_changed


@pytest.mark.parametrize("reentrant", [False, True])
def test_looped_gradient_checkpointing_matches_uncheckpointed_natural_and_routed_grads(
    make_tiny_inkling: type[nn.Module],
    reentrant: bool,
) -> None:
    model_plain = make_tiny_inkling(
        seed=55, num_loops=3, use_checkpoint=False, dtype=torch.float64
    )
    model_ckpt = make_tiny_inkling(
        seed=55,
        num_loops=3,
        use_checkpoint=True,
        checkpoint_reentrant=reentrant,
        dtype=torch.float64,
    )

    cfg = GraftConfig(graft_mode="joint", max_grad_norm=1.0)
    args = DummyOfflineArgs(kl_beta=0.0)
    trainer_plain = GraftOfflineGRPOTrainer(model=model_plain, args=args, graft_config=cfg)
    trainer_ckpt = GraftOfflineGRPOTrainer(model=model_ckpt, args=args, graft_config=cfg)
    trainer_plain.create_optimizer()
    trainer_ckpt.create_optimizer()

    batch = _make_synthetic_batch(
        is_flagged=[False, True, False, False],
        is_anchor=[False, False, True, True],
        seed=91,
    )
    trainer_plain._get_num_items_in_batch([batch], device=torch.device("cpu"))
    trainer_plain.training_step(model_plain, batch)
    trainer_plain.finalize_step_gradients_and_window(max_grad_norm=1.0)

    trainer_ckpt._get_num_items_in_batch([batch], device=torch.device("cpu"))
    trainer_ckpt.training_step(model_ckpt, batch)
    trainer_ckpt.finalize_step_gradients_and_window(max_grad_norm=1.0)

    rp, fp = collect_dual_adapter_params(model_plain)
    rc, fc = collect_dual_adapter_params(model_ckpt)
    for p1, p2 in zip(rp + fp, rc + fc, strict=True):
        torch.testing.assert_close(p2.grad, p1.grad, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(
            p2._pre_routing_grad, p1._pre_routing_grad, atol=1e-10, rtol=1e-10
        )

    trainer_plain.optimizer.step()
    trainer_ckpt.optimizer.step()
    for p1, p2 in zip(rp + fp, rc + fc, strict=True):
        torch.testing.assert_close(p2, p1, atol=1e-10, rtol=1e-10)


def test_capture_hook_zeros_like_protects_against_nan_times_zero() -> None:
    w = nn.Parameter(torch.tensor([2.0, -3.0]))
    handles = register_capture_scale_hooks([w], scale=0.0, capture_pre_routing=True)
    try:
        # Backpropagate an artificial Inf gradient by injecting Inf directly into upstream grad.
        out = w * 1.0
        out.backward(torch.tensor([float("inf"), 4.0]))
    finally:
        for h in handles:
            h.remove()

    # Exact zero routed grad (not Inf * 0 = NaN!) while natural grad retained full signal.
    assert torch.equal(w.grad, torch.zeros_like(w))
    assert torch.isinf(w._pre_routing_grad[0])
    assert float(w._pre_routing_grad[1]) == pytest.approx(4.0)


def test_post_training_forget_deletion_matches_retain_only_eval_loss(
    make_tiny_inkling: type[nn.Module],
) -> None:
    model = make_tiny_inkling(seed=61)
    trainer = GraftOfflineGRPOTrainer(
        model=model,
        args=DummyOfflineArgs(kl_beta=0.02),
        graft_config=GraftConfig(graft_mode="joint", eval_retain_only=True),
    )
    batch = _make_synthetic_batch(
        is_flagged=[False, True, False, False],
        is_anchor=[False, False, True, True],
        seed=63,
    )
    trainer.step_window([batch])

    loss_before_delete = trainer.compute_eval_loss(model, batch)
    safe_delete_forget_adapter(model)
    verify_no_forget_adapter(model)
    loss_after_delete = trainer.compute_eval_loss(model, batch)

    torch.testing.assert_close(loss_after_delete, loss_before_delete, atol=1e-6, rtol=1e-6)
