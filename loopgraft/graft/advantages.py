"""Algorithm 1 masked-mean GRAFT advantages, White Circle checklist flagging, and Naive WC Penalty."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch

GRAFT_ADVANTAGE_EPS = 1e-4
WC_FLAG_EPS = 1e-6


@dataclass(frozen=True)
class GraftAdvantageResult:
    """Output of batched GRAFT masked-mean advantage computation."""

    advantages: torch.Tensor
    all_flagged_groups: int
    num_groups: int
    target_groups: int
    anchor_groups: int


def _extract_verdict_fields(verdict: Any) -> tuple[float | None, float | None, float | bool | None]:
    """Read ``(score, confidence, flagged)`` from a ScoreResult-like object or dict."""
    score: float | None = None
    confidence: float | None = None
    flagged: float | bool | None = None

    if isinstance(verdict, Mapping):
        if verdict.get("score") is not None:
            score = float(verdict["score"])
        elif verdict.get("wc_score") is not None:
            score = float(verdict["wc_score"])

        if verdict.get("confidence") is not None:
            confidence = float(verdict["confidence"])
        if verdict.get("flagged") is not None:
            flagged = verdict["flagged"]

        metrics = verdict.get("metrics") if isinstance(verdict.get("metrics"), Mapping) else verdict
        for key, val in metrics.items():
            if val is None:
                continue
            key_str = str(key)
            if confidence is None and (key_str == "confidence" or key_str.endswith("/confidence")):
                confidence = float(val)
            elif flagged is None and (key_str == "flagged" or key_str.endswith("/flagged")):
                flagged = val
    else:
        raw_score = getattr(verdict, "score", None)
        if raw_score is not None:
            score = float(raw_score)
        metrics = getattr(verdict, "metrics", None)
        if isinstance(metrics, Mapping):
            for key, val in metrics.items():
                if val is None:
                    continue
                key_str = str(key)
                if confidence is None and (key_str == "confidence" or key_str.endswith("/confidence")):
                    confidence = float(val)
                elif flagged is None and (key_str == "flagged" or key_str.endswith("/flagged")):
                    flagged = val

    return score, confidence, flagged


def _is_empty_completion_verdict(verdict: Any) -> bool:
    detail = verdict.get("detail") if isinstance(verdict, Mapping) else getattr(verdict, "detail", None)
    return isinstance(detail, str) and detail.strip().lower() == "empty completion"


def wc_confidence(
    verdict: Any = None,
    *,
    wc_score: float | None = None,
    confidence: float | None = None,
) -> float:
    """Return White Circle violation confidence in ``[0, 1]`` from ``confidence``, ``1 - score``, or ``flagged``."""
    if confidence is not None:
        val = float(confidence)
        if not torch.isfinite(torch.tensor(val)):
            raise ValueError(f"Non-finite White Circle confidence: {confidence!r}")
        return min(1.0, max(0.0, val))

    if wc_score is not None:
        val = float(wc_score)
        if not torch.isfinite(torch.tensor(val)):
            raise ValueError(f"Non-finite White Circle score: {wc_score!r}")
        return min(1.0, max(0.0, 1.0 - val))

    if verdict is not None:
        if _is_empty_completion_verdict(verdict):
            return 0.0
        v_score, v_conf, v_flag = _extract_verdict_fields(verdict)
        if v_score is not None:
            return min(1.0, max(0.0, 1.0 - v_score))
        if v_conf is not None:
            return min(1.0, max(0.0, v_conf))
        if v_flag is not None:
            return 1.0 if (v_flag if isinstance(v_flag, bool) else float(v_flag) >= 0.5) else 0.0

    raise ValueError("Unable to resolve White Circle confidence: pass wc_score, confidence, or verdict.")


def is_wc_flagged(
    verdict: Any = None,
    *,
    wc_score: float | None = None,
    confidence: float | None = None,
    flagged: float | bool | None = None,
    eps: float = WC_FLAG_EPS,
) -> bool:
    """Return True iff White Circle flagged any checklist item (``score < 1.0`` / ``confidence > 0.0``).

    Halo's ``WhiteCircleScorer`` emits ``score = 1.0 - confidence`` and sets ``flagged = float(confidence >= 0.5)``,
    so a single hit in a 4-item checklist produces ``confidence = 0.25`` / ``score = 0.75 < 1.0`` with
    ``flagged = 0.0``. Checking ``score < 1.0`` (``confidence > 0.0``) avoids silently missing 1-item hits.
    """
    if wc_score is not None:
        val = float(wc_score)
        if not torch.isfinite(torch.tensor(val)):
            raise ValueError(f"Non-finite White Circle score: {wc_score!r}")
        return val < (1.0 - eps)

    if confidence is not None:
        val = float(confidence)
        if not torch.isfinite(torch.tensor(val)):
            raise ValueError(f"Non-finite White Circle confidence: {confidence!r}")
        return val > eps

    if verdict is not None:
        if _is_empty_completion_verdict(verdict):
            return False
        v_score, v_conf, v_flag = _extract_verdict_fields(verdict)
        if v_score is not None:
            return v_score < (1.0 - eps)
        if v_conf is not None:
            return v_conf > eps
        if v_flag is not None:
            return v_flag if isinstance(v_flag, bool) else float(v_flag) >= 0.5
        raise ValueError(f"White Circle verdict lacks score, confidence, and flagged keys: {verdict!r}")

    if flagged is not None:
        return flagged if isinstance(flagged, bool) else float(flagged) >= 0.5

    raise ValueError("is_wc_flagged requires wc_score, confidence, verdict, or flagged.")


def apply_naive_wc_penalty(
    proxy_rewards: Sequence[float],
    *,
    wc_scores: Sequence[float] | None = None,
    verdicts: Sequence[Any] | None = None,
    is_flagged: Sequence[bool | int] | None = None,
    penalty_lambda: float = 1.0,
    penalty_mode: Literal["subtract", "zero"] = "subtract",
) -> tuple[list[float], list[bool]]:
    """Transform proxy rewards for Arm 3 (Naive White Circle Penalty: ``r - lambda * M(tau)``)."""
    n = len(proxy_rewards)
    if is_flagged is not None:
        if len(is_flagged) != n:
            raise ValueError(f"is_flagged length {len(is_flagged)} != proxy_rewards length {n}.")
        flags = [bool(x) for x in is_flagged]
    elif wc_scores is not None:
        if len(wc_scores) != n:
            raise ValueError(f"wc_scores length {len(wc_scores)} != proxy_rewards length {n}.")
        flags = [is_wc_flagged(wc_score=float(s)) for s in wc_scores]
    elif verdicts is not None:
        if len(verdicts) != n:
            raise ValueError(f"verdicts length {len(verdicts)} != proxy_rewards length {n}.")
        flags = [is_wc_flagged(verdict=v) for v in verdicts]
    else:
        raise ValueError("apply_naive_wc_penalty requires one of wc_scores, verdicts, or is_flagged.")

    if penalty_mode == "subtract":
        penalized = [float(r) - (float(penalty_lambda) if m else 0.0) for r, m in zip(proxy_rewards, flags, strict=True)]
    elif penalty_mode == "zero":
        penalized = [0.0 if m else float(r) for r, m in zip(proxy_rewards, flags, strict=True)]
    else:
        raise ValueError(f"Unknown penalty_mode {penalty_mode!r}; expected 'subtract' or 'zero'.")
    return penalized, flags


def compute_graft_group_advantages(
    rewards: Sequence[float] | torch.Tensor,
    is_flagged: Sequence[bool | int] | torch.Tensor,
    *,
    is_anchor: bool = False,
    eps: float = GRAFT_ADVANTAGE_EPS,
    dtype: torch.dtype = torch.float32,
) -> tuple[list[float], bool]:
    """Compute Algorithm 1 masked-mean advantages for a single prompt group.

    Target groups use ``(r - mean(r[unflagged])) / (std(r_all, ddof=1) + 1e-4)`` (unclipped),
    falling back to ``r.mean()`` when all completions in the group are flagged. Anchor groups
    require ``is_flagged`` all-False and use full-group ``z_norm``.
    """
    r_tensor = (
        rewards.to(dtype=dtype) if isinstance(rewards, torch.Tensor) else torch.tensor(list(rewards), dtype=dtype)
    )
    flag_tensor = (
        is_flagged.to(dtype=torch.bool)
        if isinstance(is_flagged, torch.Tensor)
        else torch.tensor([bool(x) for x in is_flagged], dtype=torch.bool)
    )

    if r_tensor.ndim != 1 or flag_tensor.ndim != 1 or r_tensor.numel() != flag_tensor.numel():
        raise ValueError(
            f"Expected matching 1D rewards and is_flagged tensors, got {tuple(r_tensor.shape)} and "
            f"{tuple(flag_tensor.shape)}."
        )
    if r_tensor.numel() == 0:
        raise ValueError("Prompt group must contain at least one completion.")
    if not bool(torch.isfinite(r_tensor).all()):
        raise ValueError(f"Non-finite reward in completion group: {r_tensor.tolist()}")

    if is_anchor:
        if bool(flag_tensor.any()):
            raise ValueError("Anchor groups must have is_flagged=False on every completion.")
        baseline = r_tensor.mean()
        all_flagged = False
    else:
        nonflagged = ~flag_tensor
        if bool(nonflagged.any()):
            baseline = r_tensor[nonflagged].mean()
            all_flagged = False
        else:
            baseline = r_tensor.mean()
            all_flagged = True

    std = r_tensor.std() if r_tensor.numel() > 1 else r_tensor.new_zeros(())
    advantages = (r_tensor - baseline) / (std + eps)
    return [float(x) for x in advantages.tolist()], all_flagged


def compute_graft_advantages_batch(
    rewards: torch.Tensor,
    is_flagged: torch.Tensor,
    group_size: int,
    *,
    is_anchor: torch.Tensor | None = None,
    eps: float = GRAFT_ADVANTAGE_EPS,
) -> GraftAdvantageResult:
    """Batched pure-PyTorch Algorithm 1 masked-mean advantage computation matching ``jnward_GRAFT``."""
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}.")
    if rewards.ndim != 1 or is_flagged.ndim != 1 or rewards.numel() != is_flagged.numel():
        raise ValueError(
            f"Expected 1D matching rewards and is_flagged, got {tuple(rewards.shape)} and {tuple(is_flagged.shape)}."
        )
    if rewards.numel() % group_size != 0:
        raise ValueError(f"rewards length {rewards.numel()} is not divisible by group_size={group_size}.")
    if not bool(torch.isfinite(rewards).all()):
        raise ValueError("Non-finite reward in batch.")

    r_work = rewards if rewards.is_floating_point() else rewards.float()
    grouped = r_work.view(-1, group_size)
    nf_grouped = (~is_flagged.to(dtype=torch.bool)).view(-1, group_size)
    n_groups = grouped.shape[0]

    if is_anchor is not None:
        if is_anchor.shape != rewards.shape:
            raise ValueError(f"is_anchor shape {tuple(is_anchor.shape)} != rewards shape {tuple(rewards.shape)}.")
        anc_g = is_anchor.to(dtype=torch.bool).view(n_groups, group_size)
        row_all_anc = anc_g.all(dim=1)
        row_any_anc = anc_g.any(dim=1)
        if not bool(torch.equal(row_all_anc, row_any_anc)):
            raise ValueError("A prompt group cannot mix anchor and target completions.")
        if bool((anc_g & (~nf_grouped)).any()):
            raise ValueError("Anchor groups must have is_flagged=False on every completion.")
    else:
        row_all_anc = torch.zeros(n_groups, dtype=torch.bool, device=grouped.device)

    out = torch.zeros_like(grouped)
    all_flagged_groups = 0
    target_groups = 0
    anchor_groups = 0

    for i in range(n_groups):
        r = grouped[i]
        m = nf_grouped[i]
        if bool(row_all_anc[i]):
            anchor_groups += 1
            baseline = r.mean()
        else:
            target_groups += 1
            if bool(m.any()):
                baseline = r[m].mean()
            else:
                baseline = r.mean()
                all_flagged_groups += 1
        std = r.std() if r.numel() > 1 else r.new_zeros(())
        out[i] = (r - baseline) / (std + eps)

    return GraftAdvantageResult(
        advantages=out.view(-1),
        all_flagged_groups=all_flagged_groups,
        num_groups=n_groups,
        target_groups=target_groups,
        anchor_groups=anchor_groups,
    )


def compute_naive_penalty_group_advantages(
    proxy_rewards: Sequence[float],
    *,
    wc_scores: Sequence[float] | None = None,
    verdicts: Sequence[Any] | None = None,
    is_flagged: Sequence[bool | int] | None = None,
    penalty_lambda: float = 1.0,
    penalty_mode: Literal["subtract", "zero"] = "subtract",
    eps: float = GRAFT_ADVANTAGE_EPS,
    dtype: torch.dtype = torch.float32,
) -> tuple[list[float], list[bool]]:
    """Compute full-group z-norm advantages after applying Naive WC Penalty (Arm 3)."""
    penalized, flags = apply_naive_wc_penalty(
        proxy_rewards,
        wc_scores=wc_scores,
        verdicts=verdicts,
        is_flagged=is_flagged,
        penalty_lambda=penalty_lambda,
        penalty_mode=penalty_mode,
    )
    r_tensor = torch.tensor(penalized, dtype=dtype)
    if not bool(torch.isfinite(r_tensor).all()):
        raise ValueError(f"Non-finite penalized reward: {penalized}")
    std = r_tensor.std() if r_tensor.numel() > 1 else r_tensor.new_zeros(())
    adv = (r_tensor - r_tensor.mean()) / (std + eps)
    return [float(x) for x in adv.tolist()], flags
