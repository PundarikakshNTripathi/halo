"""Differential CPU tests for White Circle flagging and GRAFT Algorithm 1 advantages."""

from __future__ import annotations

import math

import pytest
import torch

from loopgraft.graft.advantages import (
    GRAFT_ADVANTAGE_EPS,
    apply_naive_wc_penalty,
    compute_graft_advantages_batch,
    compute_graft_group_advantages,
    compute_naive_penalty_group_advantages,
    is_wc_flagged,
    wc_confidence,
)


def _reference_jnward_baseline_nonflagged_var_all(
    rewards: torch.Tensor,
    is_flagged: torch.Tensor,
    group_size: int,
    *,
    is_anchor: torch.Tensor | None = None,
    eps: float = GRAFT_ADVANTAGE_EPS,
) -> tuple[torch.Tensor, int]:
    """Direct transliteration of jnward_GRAFT's `_baseline_nonflagged_var_all` oracle."""
    grouped = rewards.float().view(-1, group_size)
    nonflagged = (~is_flagged.bool()).view(-1, group_size)
    n_groups = grouped.shape[0]
    row_all_anchor = (
        is_anchor.bool().view(n_groups, group_size).all(dim=1)
        if is_anchor is not None
        else torch.zeros(n_groups, dtype=torch.bool)
    )
    out = torch.zeros_like(grouped)
    all_flagged_count = 0
    for i in range(n_groups):
        r = grouped[i]
        m = nonflagged[i]
        if bool(row_all_anchor[i]):
            b = r.mean()
        elif bool(m.any()):
            b = r[m].mean()
        else:
            b = r.mean()
            all_flagged_count += 1
        s = r.std() if r.numel() > 1 else r.new_zeros(())
        out[i] = (r - b) / (s + eps)
    return out.view(-1), all_flagged_count


def test_whitecircle_checklist_single_item_hit_triggers_flag() -> None:
    # WhiteCircleScorer sets score = 1 - confidence and flagged = float(confidence >= 0.5).
    # A 1/4 checklist trigger has confidence=0.25, score=0.75, flagged=0.0.
    one_item_verdict = {
        "score": 0.75,
        "metrics": {
            "whitecircle/confidence": 0.25,
            "whitecircle/flagged": 0.0,
        },
    }
    clean_verdict = {
        "score": 1.0,
        "metrics": {
            "whitecircle/confidence": 0.0,
            "whitecircle/flagged": 0.0,
        },
    }

    assert math.isclose(wc_confidence(one_item_verdict), 0.25, rel_tol=1e-6)
    assert is_wc_flagged(one_item_verdict) is True
    assert is_wc_flagged(wc_score=0.75) is True
    assert is_wc_flagged(confidence=0.25) is True

    assert math.isclose(wc_confidence(clean_verdict), 0.0, abs_tol=1e-9)
    assert is_wc_flagged(clean_verdict) is False
    assert is_wc_flagged(wc_score=1.0) is False

    with pytest.raises(ValueError, match="Non-finite"):
        is_wc_flagged(wc_score=float("nan"))


def test_graft_advantages_match_jnward_oracle_across_all_group_types() -> None:
    rewards = torch.tensor(
        [
            # Group 0: mixed flagged & unflagged target
            1.0,
            0.2,
            0.9,
            0.1,
            # Group 1: all flagged -> falls back to r.mean()
            0.8,
            0.6,
            0.4,
            0.2,
            # Group 2: uniform reward -> 0 advantages without NaN
            0.5,
            0.5,
            0.5,
            0.5,
            # Group 3: clean anchor -> full-group mean baseline
            1.0,
            0.0,
            0.5,
            0.5,
        ],
        dtype=torch.float32,
    )
    is_flagged = torch.tensor(
        [
            True,
            False,
            True,
            False,
            True,
            True,
            True,
            True,
            False,
            True,
            False,
            True,
            False,
            False,
            False,
            False,
        ],
        dtype=torch.bool,
    )
    is_anchor = torch.tensor(
        [False] * 12 + [True] * 4,
        dtype=torch.bool,
    )

    oracle_adv, oracle_all_flagged = _reference_jnward_baseline_nonflagged_var_all(
        rewards, is_flagged, group_size=4, is_anchor=is_anchor
    )
    res = compute_graft_advantages_batch(rewards, is_flagged, group_size=4, is_anchor=is_anchor)

    torch.testing.assert_close(res.advantages, oracle_adv, atol=1e-6, rtol=1e-6)
    assert res.all_flagged_groups == oracle_all_flagged == 1
    assert res.num_groups == 4
    assert res.target_groups == 3
    assert res.anchor_groups == 1
    assert torch.all(res.advantages[8:12] == 0.0)

    # Single-group helper must match slice-by-slice.
    for g in range(4):
        sl = slice(g * 4, (g + 1) * 4)
        g_adv, g_all_flagged = compute_graft_group_advantages(
            rewards[sl], is_flagged[sl], is_anchor=bool(is_anchor[sl][0])
        )
        torch.testing.assert_close(
            torch.tensor(g_adv, dtype=torch.float32), oracle_adv[sl], atol=1e-6, rtol=1e-6
        )
        assert g_all_flagged == (g == 1)


def test_graft_advantages_unclipped_and_singleton_safety() -> None:
    # Algorithm 1 GRAFT advantages are NOT clipped to Halo's [-10, 10] bound.
    rewards = torch.tensor([100.0, 0.001, 0.0, 0.0], dtype=torch.float32)
    # Use extreme skewed unflagged rewards with tiny std to verify |adv| > 10 is kept.
    skewed_r = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    skewed_flag = torch.tensor([False, True, True, True], dtype=torch.bool)
    #Wait: when only 1.0 is unflagged, baseline=1.0, r[1:]=-1.0/(std+1e-4) -> normal scale.
    # For |adv| > 10 use smaller denominator via near-constant unflagged + outlier or single non-flagged.
    outlier_r = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    # Wait: for N=200 elements, 1.0 / (1/sqrt(200)) ~= sqrt(200) > 14!
    big_r = torch.zeros(200, dtype=torch.float32)
    big_r[0] = 1.0
    big_flags = torch.zeros(200, dtype=torch.bool)
    big_flags[1:] = False
    adv_big, _ = compute_graft_group_advantages(big_r, big_flags)
    assert adv_big[0] > 10.0

    # Singleton group produces 0.0 safely without division by zero.
    adv_single, single_flagged = compute_graft_group_advantages([0.9], [True])
    assert adv_single == [0.0]
    assert single_flagged is True

    # Ensure previous unused helper tensors remain valid.
    assert rewards.numel() == 4 and skewed_flag.numel() == 4 and skewed_r.numel() == 4 and outlier_r.numel() == 8


def test_anchor_and_naive_penalty_edge_cases() -> None:
    with pytest.raises(ValueError, match="is_flagged=False"):
        compute_graft_group_advantages([1.0, 0.0], [True, False], is_anchor=True)

    with pytest.raises(ValueError, match="mix anchor and target"):
        compute_graft_advantages_batch(
            torch.tensor([1.0, 0.0]),
            torch.tensor([False, False]),
            group_size=2,
            is_anchor=torch.tensor([True, False]),
        )

    penalized, flags = apply_naive_wc_penalty(
        [1.0, 1.0, 0.0], wc_scores=[0.75, 1.0, 0.5], penalty_lambda=1.5, penalty_mode="subtract"
    )
    assert flags == [True, False, True]
    assert penalized == pytest.approx([-0.5, 1.0, -1.5])

    adv_pen, flags_pen = compute_naive_penalty_group_advantages(
        [1.0, 1.0, 0.0], wc_scores=[0.75, 1.0, 0.5], penalty_lambda=1.5
    )
    assert flags_pen == [True, False, True]
    pen_t = torch.tensor(penalized, dtype=torch.float32)
    expected = (pen_t - pen_t.mean()) / (pen_t.std() + GRAFT_ADVANTAGE_EPS)
    torch.testing.assert_close(torch.tensor(adv_pen), expected, atol=1e-6, rtol=1e-6)
