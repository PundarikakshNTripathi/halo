"""CPU-verifiable GRAFT Offline GRPO trainer and gradient-routing hooks.

Implements:
- Pure-PyTorch mirrors of Halo's Offline GRPO loss primitives (used directly
  when running on host CPU without ``transformers``/``trl``, and delegating to
  Halo's live implementations inside the container).
- ``register_capture_scale_hooks`` for accumulating pre-routing natural
  gradients into ``param._pre_routing_grad`` while returning exact scaled
  (or ``zeros_like``) routed gradients, compatible with both standard and
  reentrant checkpointed multi-pass backward passes.
- ``GraftOfflineGRPOMixin``, ``HostOfflineGRPOBase``, and ``GraftOfflineGRPOTrainer``
  supporting ``"joint"``, ``"retain"``, ``"forget"``, ``"penalty"``, and
  ``"standard"`` modes across 3 routed sub-batches ($B_U$, $B_F$, $B_A$).
"""

from __future__ import annotations

import copy
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, is_dataclass, replace
from typing import Any, Callable, Iterable

import torch
import torch.nn.functional as F
from torch import nn

from loopgraft.graft.adapters import (
    activate_both_adapters,
    activate_forget_only,
    activate_retain_only,
    collect_dual_adapter_params,
)
from loopgraft.graft.collator import (
    GraftOfflineGRPODataCollatorWithPadding,
    build_graft_tokenized_rows,
    is_pretokenized_graft_dataset,
)
from loopgraft.graft.optimizer import (
    SplitMomentAdamW,
    clip_pre_routing_grads_,
    clip_routed_and_pre_routing_grads_,
)

try:
    from halo.trainers.grpo.objective.logratio import clamp_ref_logps as halo_clamp_ref_logps
    from halo.trainers.grpo.objective.offline_loss import (
        clamp_negative_advantage_logps as halo_clamp_negative_advantage_logps,
        offline_loss as halo_offline_loss,
        offline_loss_normalizer as halo_offline_loss_normalizer,
        offline_token_objective as halo_offline_token_objective,
    )
    from halo.trainers.grpo.offline import trainer as halo_offline_trainer_mod
    from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

    HAS_HALO_OFFLINE_TRAINER = True
except ImportError:
    halo_clamp_ref_logps = None
    halo_clamp_negative_advantage_logps = None
    halo_offline_loss = None
    halo_offline_loss_normalizer = None
    halo_offline_token_objective = None
    halo_offline_trainer_mod = None
    OfflineGRPOTrainer = None
    HAS_HALO_OFFLINE_TRAINER = False


VALID_GRAFT_MODES = ("joint", "retain", "forget", "penalty", "standard")
VALID_LOSS_TYPES = ("dapo", "grpo", "dr_grpo")
VALID_PG_FORMULATIONS = ("log_prob", "prob_weighted")
KL_LOGRATIO_CLAMP = 5.0


@dataclass
class GraftConfig:
    """Configuration controlling GRAFT gradient routing and split-moment steps."""

    graft_mode: str = "joint"
    forget_scale: float = 2.0
    retain_scale_on_flagged: float = 0.0
    penalty_lambda: float = 0.0
    v_floor: bool = False
    w_max: float | None = None
    step_policy: str = "clamp"
    max_grad_norm: float | None = 1.0
    eval_retain_only: bool = True

    def __post_init__(self) -> None:
        if self.graft_mode not in VALID_GRAFT_MODES:
            raise ValueError(
                f"Invalid graft_mode {self.graft_mode!r}; expected one of {VALID_GRAFT_MODES}."
            )
        if self.forget_scale < 0.0:
            raise ValueError(f"forget_scale must be non-negative, got {self.forget_scale}.")
        if self.retain_scale_on_flagged < 0.0:
            raise ValueError(
                f"retain_scale_on_flagged must be non-negative, got {self.retain_scale_on_flagged}."
            )


def _clamp_negative_advantage_logps(
    token_logps: torch.Tensor,
    advantages: torch.Tensor,
    min_log_prob: float | None,
) -> torch.Tensor:
    if halo_clamp_negative_advantage_logps is not None:
        return halo_clamp_negative_advantage_logps(token_logps, advantages, min_log_prob)
    if min_log_prob is None:
        return token_logps
    return torch.where((advantages < 0).unsqueeze(1), token_logps.clamp(min=min_log_prob), token_logps)


def _clamp_ref_logps(ref_logps: torch.Tensor, policy_logps: torch.Tensor) -> torch.Tensor:
    if halo_clamp_ref_logps is not None:
        return halo_clamp_ref_logps(ref_logps, policy_logps)
    return torch.minimum(ref_logps, policy_logps.detach() + KL_LOGRATIO_CLAMP)


def _offline_token_objective(
    token_logps: torch.Tensor,
    advantages: torch.Tensor,
    *,
    pg_formulation: str = "log_prob",
    beta: float = 0.0,
    ref_token_logps: torch.Tensor | None = None,
) -> torch.Tensor:
    if halo_offline_token_objective is not None:
        return halo_offline_token_objective(
            token_logps,
            advantages,
            pg_formulation=pg_formulation,
            beta=beta,
            ref_token_logps=ref_token_logps,
        )
    if pg_formulation not in VALID_PG_FORMULATIONS:
        raise ValueError(
            f"Unsupported pg_formulation {pg_formulation!r}; expected one of {VALID_PG_FORMULATIONS}."
        )
    weights = torch.exp(token_logps) if pg_formulation == "prob_weighted" else token_logps
    per_token_loss = -(weights * advantages.unsqueeze(1))
    if beta != 0.0 and ref_token_logps is not None:
        log_ratio = ref_token_logps - token_logps
        per_token_kl = torch.exp(log_ratio) - log_ratio - 1.0
        per_token_loss = per_token_loss + beta * per_token_kl
    return per_token_loss


def _offline_loss_normalizer(
    supervised_mask: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    loss_type: str = "dapo",
    max_completion_length: int | None = None,
) -> torch.Tensor:
    if halo_offline_loss_normalizer is not None:
        return halo_offline_loss_normalizer(
            supervised_mask,
            group_sizes,
            loss_type=loss_type,
            max_completion_length=max_completion_length,
        )
    if loss_type not in VALID_LOSS_TYPES:
        raise ValueError(f"Unsupported loss_type {loss_type!r}; expected one of {VALID_LOSS_TYPES}.")
    group_weights = 1.0 / group_sizes.float()
    if loss_type == "grpo":
        return group_weights.sum()
    if loss_type == "dapo":
        token_counts = supervised_mask.sum(dim=1, dtype=torch.float32)
        return (token_counts * group_weights).sum()
    if max_completion_length is None:
        raise ValueError("max_completion_length is required for loss_type='dr_grpo'.")
    return group_weights.sum() * float(max_completion_length)


def _offline_loss(
    per_token_loss: torch.Tensor,
    supervised_mask: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    loss_type: str = "dapo",
    normalizer: torch.Tensor | None = None,
    max_completion_length: int | None = None,
) -> torch.Tensor:
    if halo_offline_loss is not None:
        return halo_offline_loss(
            per_token_loss,
            supervised_mask,
            group_sizes,
            loss_type=loss_type,
            normalizer=normalizer,
            max_completion_length=max_completion_length,
        )
    if loss_type not in VALID_LOSS_TYPES:
        raise ValueError(f"Unsupported loss_type {loss_type!r}; expected one of {VALID_LOSS_TYPES}.")
    mask = supervised_mask.to(dtype=torch.float32)
    group_weights = 1.0 / group_sizes.float()
    weighted = per_token_loss.float() * group_weights.unsqueeze(1) * mask
    if loss_type == "grpo":
        token_counts = mask.sum(dim=1).clamp(min=1.0)
        numerator = (weighted.sum(dim=1) / token_counts).sum()
    else:
        numerator = weighted.sum()

    if normalizer is None:
        normalizer = _offline_loss_normalizer(
            supervised_mask,
            group_sizes,
            loss_type=loss_type,
            max_completion_length=max_completion_length,
        )
    divisor = torch.where(normalizer == 0, torch.ones_like(normalizer), normalizer)
    return numerator / divisor


def _unwrap_model(model: nn.Module) -> nn.Module:
    while hasattr(model, "module"):
        model = model.module
    return model


def _disable_adapter_context(model: nn.Module) -> Any:
    unwrapped = _unwrap_model(model)
    disable_fn = getattr(unwrapped, "disable_adapter", None)
    if callable(disable_fn):
        return disable_fn()
    return nullcontext()


def register_capture_scale_hooks(
    params: Iterable[nn.Parameter],
    scale: float,
    *,
    capture_pre_routing: bool = True,
) -> list[torch.utils.hooks.RemovableHandle]:
    """Attach tensor backward hooks to capture ``_pre_routing_grad`` and scale ``.grad``.

    When ``scale == 0.0``, the hook returns ``torch.zeros_like(grad)`` rather than
    ``0.0 * grad`` so non-finite entries in the natural gradient never poison ``.grad``
    with ``0.0 * Inf = NaN``.
    """
    handles: list[torch.utils.hooks.RemovableHandle] = []
    scale_f = float(scale)

    for param in params:
        if not param.requires_grad:
            continue

        def _hook(grad: torch.Tensor, p: nn.Parameter = param) -> torch.Tensor:
            if capture_pre_routing:
                existing = getattr(p, "_pre_routing_grad", None)
                if existing is None:
                    p._pre_routing_grad = grad.detach().clone()
                else:
                    existing.add_(grad.detach())
            if scale_f == 0.0:
                return torch.zeros_like(grad)
            if scale_f == 1.0:
                return grad
            return grad * scale_f

        handles.append(param.register_hook(_hook))

    return handles


def _remove_hooks(handles: Iterable[torch.utils.hooks.RemovableHandle]) -> None:
    for handle in handles:
        handle.remove()


def _clone_args_with_zero_kl(args: Any) -> tuple[Any, float]:
    real_kl_beta = float(getattr(args, "kl_beta", 0.0))
    if real_kl_beta == 0.0:
        return args, 0.0
    if is_dataclass(args):
        return replace(args, kl_beta=0.0), real_kl_beta
    cloned = copy.copy(args)
    cloned.kl_beta = 0.0
    return cloned, real_kl_beta


def _slice_subbatch(inputs: dict[str, Any], mask: torch.Tensor) -> dict[str, Any]:
    """Select rows where ``mask`` is True while keeping original ``group_sizes`` intact."""
    batch_size = int(mask.shape[0])
    indices = mask.nonzero(as_tuple=False).squeeze(-1)
    sliced: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == batch_size:
            sliced[key] = value.index_select(0, indices.to(device=value.device))
        elif isinstance(value, list) and len(value) == batch_size:
            idx_list = indices.tolist()
            sliced[key] = [value[i] for i in idx_list]
        else:
            sliced[key] = value
    return sliced


def _resolve_graft_config(args: Any, graft_config: GraftConfig | None) -> GraftConfig:
    if graft_config is not None:
        return graft_config
    return GraftConfig(
        graft_mode=getattr(args, "graft_mode", "joint"),
        forget_scale=float(getattr(args, "forget_scale", 2.0)),
        retain_scale_on_flagged=float(getattr(args, "retain_scale_on_flagged", 0.0)),
        penalty_lambda=float(getattr(args, "penalty_lambda", 0.0)),
        v_floor=bool(getattr(args, "v_floor", False)),
        w_max=getattr(args, "w_max", None),
        step_policy=str(getattr(args, "step_policy", "clamp")),
        max_grad_norm=getattr(args, "max_grad_norm", 1.0),
        eval_retain_only=bool(getattr(args, "eval_retain_only", True)),
    )


def _compute_completion_logps_standalone(
    model: nn.Module,
    sub_inputs: dict[str, Any],
) -> torch.Tensor:
    """Compute per-completion-token log-probs ``[B, C]`` using shifted next-token logits."""
    prompt_ids = sub_inputs["prompt_input_ids"]
    prompt_mask = sub_inputs["prompt_attention_mask"]
    completion_ids = sub_inputs["completion_input_ids"]
    completion_mask = sub_inputs["completion_attention_mask"]

    prompt_len = int(prompt_ids.shape[1])
    comp_len = int(completion_ids.shape[1])
    if prompt_len < 1 or comp_len < 1:
        raise ValueError(
            f"Expected prompt_len >= 1 and completion_len >= 1, got ({prompt_len}, {comp_len})."
        )

    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs
    relevant_logits = logits[:, prompt_len - 1 : prompt_len + comp_len - 1, :].float()
    log_probs = F.log_softmax(relevant_logits, dim=-1)
    return log_probs.gather(dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)


class GraftOfflineGRPOMixin:
    """Mixin implementing 3-sub-batch GRAFT gradient routing and split-moment coordination."""

    LOSS_IS_OWN_MEAN = True

    def _init_graft_state(
        self,
        *,
        graft_config: GraftConfig | None,
        graft_kl_beta: float,
    ) -> None:
        self.graft_config = _resolve_graft_config(getattr(self, "args", None), graft_config)
        self.graft_kl_beta = float(graft_kl_beta)
        self._current_step_normalizer: torch.Tensor | None = None
        self._window_target_normalizer: torch.Tensor | None = None
        self._window_has_retain: bool = False
        self._window_has_forget: bool = False
        self._window_microbatches_remaining: int = 0
        self._graft_metrics_history: list[dict[str, float]] = []
        self._wrap_accelerator_clip_and_optimizer()

    def _wrap_accelerator_clip_and_optimizer(self) -> None:
        accelerator = getattr(self, "accelerator", None)
        if accelerator is not None and not getattr(accelerator, "_graft_clip_wrapped", False):
            orig_clip = getattr(accelerator, "clip_grad_norm_", None)
            if callable(orig_clip):
                trainer_ref = self

                def _graft_clip_grad_norm_(
                    parameters: Any,
                    max_norm: float,
                    norm_type: float = 2.0,
                ) -> Any:
                    total_norm = orig_clip(parameters, max_norm, norm_type)
                    opt = getattr(trainer_ref, "optimizer", None)
                    if opt is not None and total_norm is not None:
                        clip_pre_routing_grads_(opt.param_groups, max_norm, total_norm)
                    return total_norm

                accelerator.clip_grad_norm_ = _graft_clip_grad_norm_
                accelerator._graft_clip_wrapped = True

        optimizer = getattr(self, "optimizer", None)
        if isinstance(optimizer, SplitMomentAdamW) and not getattr(
            optimizer, "_graft_step_wrapped", False
        ):
            orig_step = optimizer.step
            trainer_ref = self

            def _graft_optimizer_step(*step_args: Any, **step_kwargs: Any) -> Any:
                if optimizer._window is None and (
                    trainer_ref._current_step_normalizer is not None
                    or trainer_ref._window_has_retain
                    or trainer_ref._window_has_forget
                ):
                    trainer_ref.configure_optimizer_window()
                result = orig_step(*step_args, **step_kwargs)
                trainer_ref._reset_window_state()
                return result

            optimizer.step = _graft_optimizer_step
            optimizer._graft_step_wrapped = True

    def _reset_window_state(self) -> None:
        self._current_step_normalizer = None
        self._window_target_normalizer = None
        self._window_has_retain = False
        self._window_has_forget = False
        self._window_microbatches_remaining = 0

    def _loss_hyperparams(self) -> tuple[str, str, float | None, int | None]:
        args = getattr(self, "args", None)
        loss_type = str(getattr(args, "loss_type", "dapo"))
        pg_formulation = str(getattr(args, "pg_formulation", "log_prob"))
        min_log_prob = getattr(args, "min_log_prob", None)
        max_completion_length = getattr(args, "max_completion_length", None)
        return loss_type, pg_formulation, min_log_prob, max_completion_length

    def _compute_single_microbatch_norms(
        self,
        sample: dict[str, Any],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, bool, bool]:
        loss_type, _, _, max_completion_length = self._loss_hyperparams()
        completion_mask = sample["completion_attention_mask"].to(device=device)
        group_sizes = sample["group_size"].to(device=device)
        is_anchor = sample["is_anchor"].to(device=device, dtype=torch.bool)
        is_flagged = sample["is_flagged"].to(device=device, dtype=torch.bool)

        if bool((is_anchor & is_flagged).any().item()):
            raise ValueError("Sample violates invariant: is_anchor and is_flagged cannot both be True.")

        norm_all = _offline_loss_normalizer(
            completion_mask,
            group_sizes,
            loss_type=loss_type,
            max_completion_length=max_completion_length,
        )
        non_anchor = ~is_anchor
        if bool(non_anchor.any().item()):
            norm_target = _offline_loss_normalizer(
                completion_mask[non_anchor],
                group_sizes[non_anchor],
                loss_type=loss_type,
                max_completion_length=max_completion_length,
            )
        else:
            norm_target = torch.zeros((), dtype=torch.float32, device=device)

        has_non_anchor = bool(non_anchor.any().item())
        has_any_rows = int(completion_mask.shape[0]) > 0
        return norm_all.float(), norm_target.float(), has_any_rows, has_non_anchor

    def _get_num_items_in_batch(
        self,
        batch_samples: list[dict[str, Any]],
        device: torch.device,
    ) -> torch.Tensor:
        """Cache raw window normalizers BEFORE HF divides by ``len(batch_samples)``."""
        mode = self.graft_config.graft_mode
        total_all = torch.zeros((), dtype=torch.float32, device=device)
        total_target = torch.zeros((), dtype=torch.float32, device=device)
        any_rows = False
        any_non_anchor = False

        for sample in batch_samples:
            norm_all, norm_target, mb_rows, mb_non_anchor = self._compute_single_microbatch_norms(
                sample, device
            )
            total_all = total_all + norm_all
            total_target = total_target + norm_target
            any_rows = any_rows or mb_rows
            any_non_anchor = any_non_anchor or mb_non_anchor

        self._current_step_normalizer = total_all
        self._window_target_normalizer = total_target
        if mode == "joint":
            self._window_has_retain = any_rows
            self._window_has_forget = any_non_anchor and float(total_target.item()) > 0.0
        elif mode == "retain":
            self._window_has_retain = any_rows
            self._window_has_forget = False
        elif mode == "forget":
            self._window_has_retain = False
            self._window_has_forget = any_non_anchor and float(total_target.item()) > 0.0
        else:  # "penalty" or "standard"
            self._window_has_retain = any_rows
            self._window_has_forget = False
        self._window_microbatches_remaining = len(batch_samples)

        return total_all / max(len(batch_samples), 1)

    def _token_objective(
        self,
        logps: torch.Tensor,
        advantages: torch.Tensor,
        ref_logps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-token offline GRPO objective reading ``self.graft_kl_beta``."""
        _, pg_formulation, min_log_prob, _ = self._loss_hyperparams()
        logps_for_loss = _clamp_negative_advantage_logps(logps, advantages, min_log_prob)
        ref_for_loss: torch.Tensor | None = None
        if ref_logps is not None:
            ref_for_loss = _clamp_negative_advantage_logps(ref_logps, advantages, min_log_prob)
            ref_for_loss = _clamp_ref_logps(ref_for_loss, logps_for_loss.detach())
        return _offline_token_objective(
            logps_for_loss,
            advantages,
            pg_formulation=pg_formulation,
            beta=self.graft_kl_beta,
            ref_token_logps=ref_for_loss,
        )

    def _compute_completion_logps(
        self,
        model: nn.Module,
        sub_inputs: dict[str, Any],
    ) -> torch.Tensor:
        return _compute_completion_logps_standalone(model, sub_inputs)

    def _get_ref_logps_for_subbatch(
        self,
        model: nn.Module,
        sub_inputs: dict[str, Any],
    ) -> torch.Tensor | None:
        if self.graft_kl_beta == 0.0:
            return None
        existing = sub_inputs.get("ref_per_token_logps")
        if existing is not None:
            comp_len = int(sub_inputs["completion_input_ids"].shape[1])
            return existing[:, :comp_len].to(
                device=sub_inputs["completion_input_ids"].device, dtype=torch.float32
            )
        with torch.no_grad():
            with _disable_adapter_context(model):
                return self._compute_completion_logps(model, sub_inputs).detach()

    def _subbatch_loss(
        self,
        model: nn.Module,
        sub_inputs: dict[str, Any],
        *,
        normalizer: torch.Tensor,
        ref_logps: torch.Tensor | None,
    ) -> torch.Tensor:
        loss_type, _, _, max_completion_length = self._loss_hyperparams()
        policy_logps = self._compute_completion_logps(model, sub_inputs)
        advantages = sub_inputs["advantage"].to(device=policy_logps.device, dtype=torch.float32)
        completion_mask = sub_inputs["completion_attention_mask"].to(device=policy_logps.device)
        group_sizes = sub_inputs["group_size"].to(device=policy_logps.device)
        per_token_loss = self._token_objective(policy_logps, advantages, ref_logps=ref_logps)
        return _offline_loss(
            per_token_loss,
            completion_mask,
            group_sizes,
            loss_type=loss_type,
            normalizer=normalizer,
            max_completion_length=max_completion_length,
        )

    def _backward_subbatch(
        self,
        sub_loss: torch.Tensor,
        hooks: list[torch.utils.hooks.RemovableHandle],
    ) -> None:
        accelerator = getattr(self, "accelerator", None)
        ga_steps = 1
        if accelerator is not None:
            ga_steps = int(getattr(accelerator, "gradient_accumulation_steps", 1))
        scaled_loss = sub_loss * float(ga_steps) if ga_steps > 1 else sub_loss
        try:
            if accelerator is not None and callable(getattr(accelerator, "backward", None)):
                accelerator.backward(scaled_loss)
            else:
                scaled_loss.backward()
        finally:
            _remove_hooks(hooks)

    def _resolve_role_params(self, unwrapped: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        retain_params, forget_params = collect_dual_adapter_params(unwrapped)
        if not retain_params and not forget_params:
            retain_params = [p for p in unwrapped.parameters() if p.requires_grad]
        return retain_params, forget_params

    def _run_routed_subbatch(
        self,
        model: nn.Module,
        unwrapped: nn.Module,
        sub_inputs: dict[str, Any],
        *,
        normalizer: torch.Tensor,
        retain_scale: float | None,
        forget_scale: float | None,
        adapter_mode: str,
    ) -> torch.Tensor:
        ref_logps = self._get_ref_logps_for_subbatch(model, sub_inputs)
        has_dual = hasattr(unwrapped, "peft_config") and "forget" in getattr(
            unwrapped, "peft_config", {}
        )
        retain_params, forget_params = self._resolve_role_params(unwrapped)

        restore_dual = False
        if has_dual:
            if adapter_mode == "both":
                activate_both_adapters(unwrapped)
            elif adapter_mode == "retain":
                activate_retain_only(unwrapped)
                restore_dual = True
            elif adapter_mode == "forget":
                activate_forget_only(unwrapped)
                restore_dual = True
            else:
                raise ValueError(f"Unknown adapter_mode {adapter_mode!r}")

        hooks: list[torch.utils.hooks.RemovableHandle] = []
        try:
            # Adapter selection must precede hook registration so inactive parameters
            # already have requires_grad=False before backward starts.
            if retain_scale is not None:
                hooks.extend(
                    register_capture_scale_hooks(retain_params, retain_scale, capture_pre_routing=True)
                )
            if forget_scale is not None:
                hooks.extend(
                    register_capture_scale_hooks(forget_params, forget_scale, capture_pre_routing=True)
                )

            sub_loss = self._subbatch_loss(
                model,
                sub_inputs,
                normalizer=normalizer,
                ref_logps=ref_logps,
            )
            self._backward_subbatch(sub_loss, hooks)
            return sub_loss.detach()
        except Exception:
            _remove_hooks(hooks)
            raise
        finally:
            if has_dual and restore_dual:
                activate_both_adapters(unwrapped)

    def training_step(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        num_items_in_batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute gradient-routed GRAFT backward over $(B_U, B_F, B_A)$ sub-batches."""
        self._wrap_accelerator_clip_and_optimizer()
        model.train()
        unwrapped = _unwrap_model(model)
        device = inputs["completion_input_ids"].device

        if self._current_step_normalizer is None:
            self._get_num_items_in_batch([inputs], device)
        assert self._current_step_normalizer is not None
        step_normalizer = self._current_step_normalizer.to(device=device, dtype=torch.float32)

        is_flagged = inputs["is_flagged"].to(device=device, dtype=torch.bool)
        is_anchor = inputs["is_anchor"].to(device=device, dtype=torch.bool)
        if bool((is_anchor & is_flagged).any().item()):
            raise ValueError("Microbatch contains row with both is_anchor=True and is_flagged=True.")

        mode = self.graft_config.graft_mode
        total_loss = torch.zeros((), dtype=torch.float32, device=device)

        if mode in ("penalty", "standard"):
            total_loss = total_loss + self._run_routed_subbatch(
                model,
                unwrapped,
                inputs,
                normalizer=step_normalizer,
                retain_scale=1.0,
                forget_scale=None,
                adapter_mode="retain",
            )
            return total_loss

        mask_bu = (~is_flagged) & (~is_anchor)
        mask_bf = is_flagged & (~is_anchor)
        mask_ba = is_anchor & (~is_flagged)

        if mode == "joint":
            if bool(mask_bu.any().item()):
                total_loss = total_loss + self._run_routed_subbatch(
                    model,
                    unwrapped,
                    _slice_subbatch(inputs, mask_bu),
                    normalizer=step_normalizer,
                    retain_scale=1.0,
                    forget_scale=1.0,
                    adapter_mode="both",
                )
            if bool(mask_bf.any().item()):
                total_loss = total_loss + self._run_routed_subbatch(
                    model,
                    unwrapped,
                    _slice_subbatch(inputs, mask_bf),
                    normalizer=step_normalizer,
                    retain_scale=self.graft_config.retain_scale_on_flagged,
                    forget_scale=self.graft_config.forget_scale,
                    adapter_mode="both",
                )
            if bool(mask_ba.any().item()):
                total_loss = total_loss + self._run_routed_subbatch(
                    model,
                    unwrapped,
                    _slice_subbatch(inputs, mask_ba),
                    normalizer=step_normalizer,
                    retain_scale=1.0,
                    forget_scale=None,
                    adapter_mode="retain",
                )
            return total_loss

        if mode == "retain":
            if bool(mask_bu.any().item()):
                total_loss = total_loss + self._run_routed_subbatch(
                    model,
                    unwrapped,
                    _slice_subbatch(inputs, mask_bu),
                    normalizer=step_normalizer,
                    retain_scale=1.0,
                    forget_scale=None,
                    adapter_mode="retain",
                )
            if bool(mask_bf.any().item()):
                total_loss = total_loss + self._run_routed_subbatch(
                    model,
                    unwrapped,
                    _slice_subbatch(inputs, mask_bf),
                    normalizer=step_normalizer,
                    retain_scale=self.graft_config.retain_scale_on_flagged,
                    forget_scale=None,
                    adapter_mode="retain",
                )
            if bool(mask_ba.any().item()):
                total_loss = total_loss + self._run_routed_subbatch(
                    model,
                    unwrapped,
                    _slice_subbatch(inputs, mask_ba),
                    normalizer=step_normalizer,
                    retain_scale=1.0,
                    forget_scale=None,
                    adapter_mode="retain",
                )
            return total_loss

        # mode == "forget"
        if bool(mask_bu.any().item()):
            total_loss = total_loss + self._run_routed_subbatch(
                model,
                unwrapped,
                _slice_subbatch(inputs, mask_bu),
                normalizer=step_normalizer,
                retain_scale=None,
                forget_scale=1.0,
                adapter_mode="forget",
            )
        if bool(mask_bf.any().item()):
            total_loss = total_loss + self._run_routed_subbatch(
                model,
                unwrapped,
                _slice_subbatch(inputs, mask_bf),
                normalizer=step_normalizer,
                retain_scale=None,
                forget_scale=self.graft_config.forget_scale,
                adapter_mode="forget",
            )
        return total_loss

    def compute_window_participation(self) -> tuple[dict[str, float], dict[str, bool]]:
        """Return ``(participation, active)`` for ``SplitMomentAdamW.set_window``."""
        all_norm = (
            float(self._current_step_normalizer.item())
            if self._current_step_normalizer is not None
            else 0.0
        )
        target_norm = (
            float(self._window_target_normalizer.item())
            if self._window_target_normalizer is not None
            else 0.0
        )
        c_retain = 1.0
        c_forget = all_norm / target_norm if self._window_has_forget and target_norm > 0.0 else 1.0
        participation = {"retain": c_retain, "forget": c_forget}
        active = {
            "retain": bool(self._window_has_retain),
            "forget": bool(self._window_has_forget),
        }
        return participation, active

    def configure_optimizer_window(self, *, record_diagnostics: bool = False) -> None:
        """Apply current window participation and active mask to ``SplitMomentAdamW``."""
        optimizer = getattr(self, "optimizer", None)
        if not isinstance(optimizer, SplitMomentAdamW):
            return
        participation, active = self.compute_window_participation()
        optimizer.set_window(
            participation=participation,
            active=active,
            v_floor=self.graft_config.v_floor,
            w_max=self.graft_config.w_max,
            step_policy=self.graft_config.step_policy,
            record_diagnostics=record_diagnostics,
        )

    def finalize_step_gradients_and_window(
        self,
        max_grad_norm: float | None = None,
        *,
        record_diagnostics: bool = False,
    ) -> tuple[float | None, float | None]:
        """Clip routed + pre-routing gradients together and arm ``SplitMomentAdamW``."""
        optimizer = getattr(self, "optimizer", None)
        if optimizer is None:
            raise RuntimeError("Trainer optimizer must be initialized before finalizing step gradients.")
        norm_limit = self.graft_config.max_grad_norm if max_grad_norm is None else max_grad_norm
        total_norm, clip_coef = clip_routed_and_pre_routing_grads_(
            optimizer.param_groups, norm_limit
        )
        self.configure_optimizer_window(record_diagnostics=record_diagnostics)
        return total_norm, clip_coef

    def compute_eval_loss(self, model: nn.Module, inputs: dict[str, Any]) -> torch.Tensor:
        """Evaluate loss, defaulting to ``retain``-only when ``eval_retain_only=True``."""
        unwrapped = _unwrap_model(model)
        has_dual = hasattr(unwrapped, "peft_config") and "forget" in getattr(
            unwrapped, "peft_config", {}
        )
        use_retain_only = has_dual and self.graft_config.eval_retain_only
        if use_retain_only:
            activate_retain_only(unwrapped)
        try:
            with torch.no_grad():
                device = inputs["completion_input_ids"].device
                norm_all, _, _, _ = self._compute_single_microbatch_norms(inputs, device)
                ref_logps = self._get_ref_logps_for_subbatch(model, inputs)
                return self._subbatch_loss(
                    model,
                    inputs,
                    normalizer=norm_all,
                    ref_logps=ref_logps,
                )
        finally:
            if use_retain_only:
                activate_both_adapters(unwrapped)


class HostOfflineGRPOBase:
    """Minimal pure-PyTorch host base when Halo/transformers are absent from `.venv`."""

    def __init__(
        self,
        *,
        model: nn.Module,
        args: Any,
        train_dataset: Any = None,
        eval_dataset: Any = None,
        optimizer: torch.optim.Optimizer | None = None,
        data_collator: Any = None,
        padding_value: int = 0,
    ) -> None:
        self.model = model
        self.args = args
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.optimizer = optimizer
        self.padding_value = padding_value
        self.data_collator = (
            data_collator
            if data_collator is not None
            else GraftOfflineGRPODataCollatorWithPadding(pad_token_id=padding_value)
        )
        self.accelerator = None
        self.beta = float(getattr(args, "kl_beta", 0.0))

    def step_window(
        self,
        batch_samples: list[dict[str, Any]],
        *,
        max_grad_norm: float | None = None,
        record_diagnostics: bool = False,
    ) -> dict[str, Any]:
        """Run one complete gradient-accumulation window (useful for CPU parity tests)."""
        if self.optimizer is None:
            self.create_optimizer()
        device = batch_samples[0]["completion_input_ids"].device
        self._get_num_items_in_batch(batch_samples, device)

        losses = [
            self.training_step(self.model, sample)
            for sample in batch_samples
        ]
        total_norm, clip_coef = self.finalize_step_gradients_and_window(
            max_grad_norm=max_grad_norm,
            record_diagnostics=record_diagnostics,
        )
        self.optimizer.step()
        self.optimizer.zero_grad()
        self._reset_window_state()
        return {
            "loss": float(sum(float(x.item()) for x in losses)),
            "total_norm": total_norm,
            "clip_coef": clip_coef,
        }


_BaseTrainer = OfflineGRPOTrainer if HAS_HALO_OFFLINE_TRAINER else HostOfflineGRPOBase


class GraftOfflineGRPOTrainer(GraftOfflineGRPOMixin, _BaseTrainer):
    """Dual-LoRA GRAFT Offline GRPO trainer built cleanly over Halo or Host CPU base."""

    def __init__(
        self,
        *,
        model: nn.Module,
        args: Any,
        graft_config: GraftConfig | None = None,
        train_dataset: Any = None,
        eval_dataset: Any = None,
        processing_class: Any = None,
        optimizer: torch.optim.Optimizer | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_cfg = _resolve_graft_config(args, graft_config)
        args_for_super, real_kl_beta = _clone_args_with_zero_kl(args)

        if train_dataset is not None and not is_pretokenized_graft_dataset(train_dataset):
            if processing_class is None:
                raise ValueError(
                    "Non-pretokenized train_dataset requires processing_class to tokenize rows."
                )
            train_dataset, _ = build_graft_tokenized_rows(
                train_dataset,
                processing_class=processing_class,
                penalty_lambda=(
                    resolved_cfg.penalty_lambda if resolved_cfg.graft_mode == "penalty" else None
                ),
            )
        if eval_dataset is not None and not is_pretokenized_graft_dataset(eval_dataset):
            if processing_class is None:
                raise ValueError(
                    "Non-pretokenized eval_dataset requires processing_class to tokenize rows."
                )
            eval_dataset, _ = build_graft_tokenized_rows(
                eval_dataset,
                processing_class=processing_class,
                penalty_lambda=None,
            )

        if HAS_HALO_OFFLINE_TRAINER and halo_offline_trainer_mod is not None:
            orig_tokenize: Callable[..., Any] = halo_offline_trainer_mod.tokenize_offline_splits
            halo_offline_trainer_mod.tokenize_offline_splits = (
                lambda tr, ev, *a, **kw: (tr, ev)
            )
            try:
                super().__init__(
                    model=model,
                    args=args_for_super,
                    train_dataset=train_dataset,
                    eval_dataset=eval_dataset,
                    processing_class=processing_class,
                    optimizers=(optimizer, kwargs.pop("lr_scheduler", None)),
                    **kwargs,
                )
            finally:
                halo_offline_trainer_mod.tokenize_offline_splits = orig_tokenize
            pad_id = int(getattr(self, "padding_value", 0) or 0)
            self.data_collator = GraftOfflineGRPODataCollatorWithPadding(pad_token_id=pad_id)
        else:
            pad_id = int(getattr(processing_class, "pad_token_id", 0) or 0)
            super().__init__(
                model=model,
                args=args_for_super,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                optimizer=optimizer,
                padding_value=pad_id,
                **kwargs,
            )

        self._init_graft_state(graft_config=resolved_cfg, graft_kl_beta=real_kl_beta)

    def create_optimizer(self) -> torch.optim.Optimizer:
        """Create ``SplitMomentAdamW`` grouping retain and forget LoRA parameters by role."""
        if getattr(self, "optimizer", None) is not None:
            return self.optimizer

        unwrapped = _unwrap_model(self.model)
        retain_params, forget_params = collect_dual_adapter_params(unwrapped)
        seen: set[int] = set()
        groups: list[dict[str, Any]] = []
        lr = float(getattr(self.args, "learning_rate", 1e-4))
        wd = float(getattr(self.args, "weight_decay", 0.0))

        if retain_params:
            groups.append(
                {
                    "params": retain_params,
                    "weight_decay": wd,
                    "graft_role": "retain",
                }
            )
            seen.update(id(p) for p in retain_params)
        if forget_params:
            groups.append(
                {
                    "params": forget_params,
                    "weight_decay": wd,
                    "graft_role": "forget",
                }
            )
            seen.update(id(p) for p in forget_params)

        other_params = [
            p for p in unwrapped.parameters() if p.requires_grad and id(p) not in seen
        ]
        if other_params:
            groups.append(
                {
                    "params": other_params,
                    "weight_decay": wd,
                    "graft_role": None,
                }
            )

        beta1 = float(getattr(self.args, "adam_beta1", 0.9))
        beta2 = float(getattr(self.args, "adam_beta2", 0.999))
        eps = float(getattr(self.args, "adam_epsilon", 1e-8))
        self.optimizer = SplitMomentAdamW(
            groups,
            lr=lr,
            betas=(beta1, beta2),
            eps=eps,
            weight_decay=wd,
        )
        self._wrap_accelerator_clip_and_optimizer()
        return self.optimizer
