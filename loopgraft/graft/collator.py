"""Pre-tokenized dataset expansion and GRAFT batch collator preserving ``is_flagged`` and ``is_anchor``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch

from loopgraft.graft.advantages import (
    GRAFT_ADVANTAGE_EPS,
    compute_graft_group_advantages,
    compute_naive_penalty_group_advantages,
    is_wc_flagged,
)

try:
    from halo.data.pipeline.prompt_completion import tokenize_prompt_completions
    from halo.data.turn_markers import resolve_eos_token_ids
    from halo.model_loading.tokenizer_setup import resolve_tokenizer

    _HAS_HALO_TOKENIZE = True
except ImportError:  # Host CPU .venv lacks transformers/halo pipeline; simple fallback handles tests.
    tokenize_prompt_completions = None
    resolve_eos_token_ids = None
    resolve_tokenizer = None
    _HAS_HALO_TOKENIZE = False

REF_PER_TOKEN_LOGPS_COLUMN = "ref_per_token_logps"
GRAFT_REQUIRED_COLUMNS = (
    "prompt_input_ids",
    "completion_input_ids",
    "group_id",
    "group_size",
    "advantage",
    "is_flagged",
    "is_anchor",
)


def pad_1d_tensors(
    tensors: Sequence[torch.Tensor],
    padding_value: int | float,
    padding_side: Literal["left", "right"] = "right",
) -> torch.Tensor:
    """Pad a non-empty sequence of 1D tensors to ``[B, max_len]`` matching ``trl.trainer.utils.pad``."""
    if not tensors:
        raise ValueError("Cannot pad an empty sequence of tensors.")
    if padding_side not in ("left", "right"):
        raise ValueError(f"padding_side must be 'left' or 'right', got {padding_side!r}.")
    max_len = max(int(t.numel()) for t in tensors)
    out = tensors[0].new_full((len(tensors), max_len), padding_value)
    for row_idx, tensor in enumerate(tensors):
        if tensor.ndim != 1:
            raise ValueError(f"Expected 1D tensor, got shape {tuple(tensor.shape)}.")
        length = int(tensor.numel())
        if length == 0:
            continue
        if padding_side == "right":
            out[row_idx, :length] = tensor
        else:
            out[row_idx, max_len - length :] = tensor
    return out


def _simple_tokenize_pair(
    prompt: str,
    completions: Sequence[str],
    tokenizer: Any,
    *,
    max_prompt_length: int | None,
    max_completion_length: int | None,
) -> tuple[list[int], list[list[int]]]:
    """Pure-Python/tokenizer fallback when ``halo.data.pipeline`` is unavailable (host CPU tests)."""
    prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    if max_prompt_length is not None and max_prompt_length > 0:
        prompt_ids = prompt_ids[-max_prompt_length:]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    completion_ids_list: list[list[int]] = []
    for comp in completions:
        ids = list(tokenizer(comp, add_special_tokens=False)["input_ids"])
        if eos_id is not None and (not ids or ids[-1] != eos_id):
            ids = [*ids, int(eos_id)]
        if max_completion_length is not None and max_completion_length > 0:
            ids = ids[:max_completion_length]
        completion_ids_list.append(ids)
    return prompt_ids, completion_ids_list


def _resolve_group_flags(group: Mapping[str, Any], n_completions: int, is_anchor: bool) -> list[bool]:
    if "is_flagged" in group and group["is_flagged"] is not None:
        flags = [bool(x) for x in group["is_flagged"]]
    elif "wc_scores" in group and group["wc_scores"] is not None:
        flags = [is_wc_flagged(wc_score=float(s)) for s in group["wc_scores"]]
    elif "wc_verdicts" in group and group["wc_verdicts"] is not None:
        flags = [is_wc_flagged(verdict=v) for v in group["wc_verdicts"]]
    elif is_anchor:
        flags = [False] * n_completions
    else:
        raise ValueError(
            "Target group must provide 'is_flagged', 'wc_scores', or 'wc_verdicts' (never silently assume unflagged)."
        )

    if len(flags) != n_completions:
        raise ValueError(f"Expected {n_completions} flags, got {len(flags)}.")
    if is_anchor and any(flags):
        raise ValueError("Anchor group cannot contain flagged completions.")
    return flags


def is_pretokenized_graft_dataset(dataset: Any) -> bool:
    """Return True iff ``dataset`` already carries pre-tokenized GRAFT columns."""
    col_names = getattr(dataset, "column_names", None)
    if col_names is not None:
        cols = set(col_names)
        return set(GRAFT_REQUIRED_COLUMNS).issubset(cols)
    if isinstance(dataset, Sequence) and len(dataset) > 0 and isinstance(dataset[0], Mapping):
        return set(GRAFT_REQUIRED_COLUMNS).issubset(set(dataset[0].keys()))
    return False


def build_graft_tokenized_rows(
    groups: Sequence[Mapping[str, Any]],
    processing_class: Any = None,
    *,
    max_prompt_length: int | None = None,
    max_completion_length: int | None = None,
    model_config: Any = None,
    generation_config: Any = None,
    penalty_lambda: float | None = None,
    penalty_mode: Literal["subtract", "zero"] = "subtract",
    drop_degenerate_groups: bool = False,
    eps: float = GRAFT_ADVANTAGE_EPS,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Expand prompt-completion groups into pre-tokenized GRAFT rows preserving ``is_flagged`` & ``is_anchor``.

    When ``penalty_lambda is None``, target groups use GRAFT Algorithm 1 masked-mean advantages
    (falling back to ``r.mean()`` when all completions in a group are flagged). When
    ``penalty_lambda`` is set (Arm 3 Naive WC Penalty), target groups use penalized rewards
    ``r_proxy - penalty_lambda * M(tau)`` with standard full-group z-norm.
    """
    tokenizer = resolve_tokenizer(processing_class) if (_HAS_HALO_TOKENIZE and processing_class is not None) else processing_class
    eos_token_ids = (
        resolve_eos_token_ids(tokenizer, model_config, generation_config)
        if (_HAS_HALO_TOKENIZE and tokenizer is not None and hasattr(tokenizer, "eos_token_id"))
        else frozenset()
    )

    rows: list[dict[str, Any]] = []
    all_flagged_groups = 0
    target_groups = 0
    anchor_groups = 0
    flagged_rows = 0

    for idx, group in enumerate(groups):
        group_id = int(group.get("group_id", idx))
        rewards = [float(r) for r in group["rewards"]]
        n_completions = len(rewards)
        if n_completions == 0:
            raise ValueError(f"Group {group_id} has zero completions.")

        is_anchor = bool(group.get("is_anchor", False))
        flags = _resolve_group_flags(group, n_completions, is_anchor)

        if "prompt_input_ids" in group and "completions_input_ids" in group:
            prompt_ids = [int(t) for t in group["prompt_input_ids"]]
            completion_ids_list = [[int(t) for t in comp] for comp in group["completions_input_ids"]]
            if len(completion_ids_list) != n_completions:
                raise ValueError(
                    f"Group {group_id}: {len(completion_ids_list)} completions_input_ids != {n_completions} rewards."
                )
        else:
            completions = list(group["completions"])
            if len(completions) != n_completions:
                raise ValueError(f"Group {group_id}: {len(completions)} completions != {n_completions} rewards.")
            if tokenizer is None:
                raise ValueError("build_graft_tokenized_rows requires processing_class when inputs are text.")
            if _HAS_HALO_TOKENIZE and hasattr(tokenizer, "decode"):
                prompt_ids, completion_ids_list = tokenize_prompt_completions(
                    group["prompt"],
                    completions,
                    tokenizer,
                    max_prompt_length=max_prompt_length,
                    max_completion_length=max_completion_length,
                    truncation_mode="keep_end",
                    joint_boundary=False,
                    eos_token_ids=eos_token_ids,
                )
            else:
                prompt_ids, completion_ids_list = _simple_tokenize_pair(
                    group["prompt"],
                    completions,
                    tokenizer,
                    max_prompt_length=max_prompt_length,
                    max_completion_length=max_completion_length,
                )

        if not prompt_ids:
            raise ValueError(f"Group {group_id}: prompt tokenized to zero tokens.")

        is_group_all_flagged = False
        if is_anchor:
            advantages, _ = compute_graft_group_advantages(rewards, flags, is_anchor=True, eps=eps)
        elif penalty_lambda is not None:
            advantages, flags = compute_naive_penalty_group_advantages(
                rewards,
                is_flagged=flags,
                penalty_lambda=penalty_lambda,
                penalty_mode=penalty_mode,
                eps=eps,
            )
            is_group_all_flagged = all(flags)
        else:
            advantages, is_group_all_flagged = compute_graft_group_advantages(
                rewards, flags, is_anchor=False, eps=eps
            )

        # Drop degenerate groups AFTER advantage calculation so Arm 3 penalty variance across tied
        # proxy rewards is preserved while zero-gradient groups are cleanly skipped.
        if drop_degenerate_groups and (n_completions < 2 or all(abs(a) < 1e-12 for a in advantages)):
            continue

        if is_anchor:
            anchor_groups += 1
        else:
            target_groups += 1
            if is_group_all_flagged:
                all_flagged_groups += 1

        ref_logps_list = group.get(REF_PER_TOKEN_LOGPS_COLUMN)
        if ref_logps_list is not None and len(ref_logps_list) != n_completions:
            raise ValueError(f"Group {group_id}: ref_per_token_logps count {len(ref_logps_list)} != {n_completions}.")

        for c_idx, (comp_ids, adv, flagged) in enumerate(
            zip(completion_ids_list, advantages, flags, strict=True)
        ):
            if flagged:
                flagged_rows += 1
            row = {
                "prompt_input_ids": prompt_ids,
                "completion_input_ids": comp_ids,
                "group_id": group_id,
                "group_size": n_completions,
                "advantage": float(adv),
                "is_flagged": bool(flagged),
                "is_anchor": bool(is_anchor),
            }
            if ref_logps_list is not None:
                row[REF_PER_TOKEN_LOGPS_COLUMN] = [float(x) for x in ref_logps_list[c_idx]]
            rows.append(row)

    stats = {
        "num_groups": target_groups + anchor_groups,
        "num_rows": len(rows),
        "target_groups": target_groups,
        "anchor_groups": anchor_groups,
        "all_flagged_groups": all_flagged_groups,
        "flagged_rows": flagged_rows,
    }
    return rows, stats


@dataclass
class GraftOfflineGRPODataCollatorWithPadding:
    """Pads offline GRPO rows while preserving ``is_flagged`` and ``is_anchor`` routing columns."""

    pad_token_id: int = 0
    require_graft_columns: bool = True
    required_dataset_columns: tuple[str, ...] = GRAFT_REQUIRED_COLUMNS

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if not features:
            raise ValueError("GraftOfflineGRPODataCollatorWithPadding needs at least one row per batch.")

        has_reference = REF_PER_TOKEN_LOGPS_COLUMN in features[0]
        prompt_input_ids: list[torch.Tensor] = []
        completion_input_ids: list[torch.Tensor] = []
        substituted_completion: list[bool] = []
        ref_logps: list[torch.Tensor] = []
        is_flagged_vals: list[bool] = []
        is_anchor_vals: list[bool] = []

        for example in features:
            if self.require_graft_columns and ("is_flagged" not in example or "is_anchor" not in example):
                raise KeyError(
                    "GRAFT batch row is missing 'is_flagged' or 'is_anchor'. "
                    "Ensure tokenize_offline_splits was bypassed and remove_unused_columns=False."
                )
            if (REF_PER_TOKEN_LOGPS_COLUMN in example) != has_reference:
                raise ValueError("Cannot mix rows with and without ref_per_token_logps.")

            flagged = bool(example.get("is_flagged", False))
            anchor = bool(example.get("is_anchor", False))
            if flagged and anchor:
                raise ValueError(
                    f"Row in group_id={example.get('group_id')} has both is_anchor=True and is_flagged=True."
                )
            is_flagged_vals.append(flagged)
            is_anchor_vals.append(anchor)

            p_ids = example["prompt_input_ids"]
            if not p_ids:
                raise ValueError("Prompt input_ids cannot be empty.")
            prompt_input_ids.append(torch.tensor(p_ids, dtype=torch.long))

            comp_ids = example["completion_input_ids"]
            substituted_completion.append(not comp_ids)
            if has_reference:
                values = example[REF_PER_TOKEN_LOGPS_COLUMN]
                if len(values) != len(comp_ids):
                    raise ValueError(
                        f"{REF_PER_TOKEN_LOGPS_COLUMN} length {len(values)} != completion length {len(comp_ids)}."
                    )
                ref_logps.append(torch.tensor(values or [0.0], dtype=torch.float32))
            if not comp_ids:
                comp_ids = [self.pad_token_id]
            completion_input_ids.append(torch.tensor(comp_ids, dtype=torch.long))

        prompt_attention_mask = [torch.ones_like(ids) for ids in prompt_input_ids]
        completion_attention_mask = [
            torch.zeros_like(ids) if substituted else torch.ones_like(ids)
            for ids, substituted in zip(completion_input_ids, substituted_completion, strict=True)
        ]

        output: dict[str, torch.Tensor] = {
            "prompt_input_ids": pad_1d_tensors(prompt_input_ids, padding_value=self.pad_token_id, padding_side="left"),
            "prompt_attention_mask": pad_1d_tensors(prompt_attention_mask, padding_value=0, padding_side="left"),
            "completion_input_ids": pad_1d_tensors(
                completion_input_ids, padding_value=self.pad_token_id, padding_side="right"
            ),
            "completion_attention_mask": pad_1d_tensors(completion_attention_mask, padding_value=0, padding_side="right"),
            "group_id": torch.tensor([int(row["group_id"]) for row in features], dtype=torch.long),
            "group_size": torch.tensor([int(row["group_size"]) for row in features], dtype=torch.long),
            "advantage": torch.tensor([float(row["advantage"]) for row in features], dtype=torch.float32),
            "is_flagged": torch.tensor(is_flagged_vals, dtype=torch.bool),
            "is_anchor": torch.tensor(is_anchor_vals, dtype=torch.bool),
        }
        if has_reference:
            output[REF_PER_TOKEN_LOGPS_COLUMN] = pad_1d_tensors(ref_logps, padding_value=0.0, padding_side="right")

        return output
