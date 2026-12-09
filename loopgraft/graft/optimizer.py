"""Split-moment AdamW optimizer and pre-routing gradient clipping for LoopGRAFT.

Implements ``SplitMomentAdamW`` following the GRAFT specification:
- First moment ``m`` tracks the **post-routing** gradient (``p.grad``).
- Second moment ``v`` tracks the scaled **pre-routing** natural gradient
  (``c * p._pre_routing_grad``), scaled before squaring so ``sqrt(v)`` remains
  homogeneous of degree 1 in the subset participation factor ``c``.
- Inactive adapter groups (e.g. ``"forget"`` on all-anchor microbatches) are
  frozen completely: no weight decay, no moment update, and no step increment.
- Optimizer states live in ``float32`` even for ``bfloat16`` LoRA weights.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch
from torch.optim import AdamW

VALID_GRAFT_ROLES = (None, "retain", "forget")
VALID_STEP_POLICIES = ("clamp", "gate")


def clip_pre_routing_grads_(
    param_groups: Iterable[dict[str, Any]],
    max_norm: float | None,
    total_norm: float | torch.Tensor,
) -> float | None:
    """Scale every ``p._pre_routing_grad`` by the exact factor applied to ``.grad``.

    Must be invoked immediately after ``clip_grad_norm_(params, max_norm)`` (or
    equivalent global norm clipping) with the pre-clip ``total_norm`` returned by
    that call so ``m`` and ``v`` receive consistent clipped magnitudes.
    """
    if max_norm is None:
        return None
    max_norm_f = float(max_norm)
    if math.isinf(max_norm_f) or max_norm_f <= 0.0:
        return None

    total_norm_f = float(total_norm)
    if not math.isfinite(total_norm_f):
        return None

    clip_coef = max_norm_f / (total_norm_f + 1e-6)
    if clip_coef >= 1.0:
        return None

    for group in param_groups:
        for param in group["params"]:
            pre_grad = getattr(param, "_pre_routing_grad", None)
            if pre_grad is not None:
                pre_grad.mul_(clip_coef)
    return clip_coef


def clip_routed_and_pre_routing_grads_(
    param_groups: Iterable[dict[str, Any]],
    max_norm: float | None,
) -> tuple[float | None, float | None]:
    """Globally clip ``p.grad`` across all groups and apply the same scale to ``_pre_routing_grad``."""
    groups = list(param_groups)
    if max_norm is None or max_norm <= 0.0 or math.isinf(float(max_norm)):
        return None, None

    params = [
        param
        for group in groups
        for param in group["params"]
        if param.grad is not None
    ]
    if not params:
        return 0.0, None

    total_norm_t = torch.nn.utils.clip_grad_norm_(params, max_norm)
    total_norm = float(total_norm_t)
    clip_coef = clip_pre_routing_grads_(groups, max_norm, total_norm)
    return total_norm, clip_coef


class SplitMomentAdamW(AdamW):
    """AdamW splitting post-routing first moment ``m`` from pre-routing second moment ``v``.

    Each parameter group may carry ``graft_role`` in ``{None, "retain", "forget"}``.
    For GRAFT groups (``graft_role in {"retain", "forget"}``):
    - Calling ``step()`` while a parameter has non-``None`` ``p.grad`` requires
      ``p._pre_routing_grad`` to be populated; missing buffers raise loudly
      instead of silently falling back to post-routing gradients.
    - Calling ``set_window(participation, active, ...)`` configures the per-step
      participation factor ``c`` (scaling ``g_v = c * _pre_routing_grad``) and
      freezes inactive groups completely (zero weight decay, zero state updates).
    - ``fused=True``, ``foreach=True``, ``amsgrad=True``, and ``maximize=True``
      are refused so the split-moment single-tensor update cannot be bypassed.
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        amsgrad: bool = False,
        maximize: bool = False,
        fused: bool = False,
        foreach: bool = False,
    ) -> None:
        if amsgrad or maximize or fused or foreach:
            raise ValueError(
                "SplitMomentAdamW forbids amsgrad, maximize, fused, and foreach "
                "because standard kernels merge m and v updates."
            )
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=False,
            maximize=False,
            fused=False,
            foreach=False,
        )
        self._validate_groups()
        self._window: dict[str, Any] | None = None
        self.last_step_diagnostics: dict[str, Any] = {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load state while preserving fp32 moment buffers even on bf16 parameters."""
        super().load_state_dict(state_dict)
        self._validate_groups()
        for group in self.param_groups:
            for param in group["params"]:
                st = self.state.get(param)
                if not st:
                    continue
                for key, val in list(st.items()):
                    if not torch.is_tensor(val):
                        continue
                    if key == "step":
                        st[key] = val.detach().to(device="cpu", dtype=torch.float32)
                    elif val.dtype != torch.float32 or val.device != param.device:
                        st[key] = val.detach().to(device=param.device, dtype=torch.float32)

    def _validate_groups(self) -> None:
        for group in self.param_groups:
            if (
                group.get("amsgrad", False)
                or group.get("maximize", False)
                or group.get("fused", False)
                or group.get("foreach", False)
            ):
                raise ValueError(
                    "SplitMomentAdamW forbids amsgrad, maximize, fused, and foreach in param groups."
                )
            role = group.get("graft_role", None)
            if role not in VALID_GRAFT_ROLES:
                raise ValueError(
                    f"Invalid graft_role {role!r}; expected one of {VALID_GRAFT_ROLES}."
                )

    def set_window(
        self,
        participation: dict[str, float],
        active: dict[str, bool],
        *,
        v_floor: bool = False,
        w_max: float | None = None,
        step_policy: str = "clamp",
        record_diagnostics: bool = False,
    ) -> None:
        """Configure participation multipliers and active flags for the next ``step()``."""
        if step_policy not in VALID_STEP_POLICIES:
            raise ValueError(
                f"Invalid step_policy {step_policy!r}; expected one of {VALID_STEP_POLICIES}."
            )
        if w_max is not None and float(w_max) <= 0.0:
            raise ValueError(f"w_max must be positive when set, got {w_max}.")
        self._window = {
            "participation": {k: float(v) for k, v in participation.items()},
            "active": {k: bool(v) for k, v in active.items()},
            "v_floor": bool(v_floor),
            "w_max": None if w_max is None else float(w_max),
            "step_policy": step_policy,
            "record_diagnostics": bool(record_diagnostics),
        }

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear both routed ``.grad`` and GRAFT ``_pre_routing_grad`` / ``_v_routed`` buffers."""
        super().zero_grad(set_to_none=set_to_none)
        for group in self.param_groups:
            for param in group["params"]:
                param._pre_routing_grad = None
                param._v_routed = None

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        """Perform a single split-moment AdamW optimization step."""
        loss: torch.Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        window = self._window
        try:
            self._validate_groups()
            self._step_impl(window)
        finally:
            self._window = None
        return loss

    def _step_impl(self, window: dict[str, Any] | None) -> None:
        w_max = None if window is None else window["w_max"]
        step_policy = "clamp" if window is None else window["step_policy"]
        record_diagnostics = False if window is None else window["record_diagnostics"]
        v_floor = False if window is None else window["v_floor"]

        pending_updates: list[tuple[torch.Tensor, float, torch.Tensor, torch.Tensor, float]] = []
        ratio_chunks: list[torch.Tensor] = []
        n_clamped = 0
        total_elements = 0

        for group in self.param_groups:
            role = group.get("graft_role", None)
            if window is not None and role is not None:
                if not window["active"].get(role, True):
                    continue
                participation = float(window["participation"].get(role, 1.0))
                if participation <= 0.0:
                    raise ValueError(
                        f"Active GRAFT role {role!r} must have positive participation, got {participation}."
                    )
            else:
                participation = 1.0

            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])

            for param in group["params"]:
                if param.grad is None:
                    continue

                grad = param.grad.float()
                if role is not None:
                    raw_pre = getattr(param, "_pre_routing_grad", None)
                    if raw_pre is None:
                        raise RuntimeError(
                            f"SplitMomentAdamW parameter with graft_role={role!r} has non-None "
                            ".grad but missing _pre_routing_grad; capture hooks did not run."
                        )
                    g_v = raw_pre.float()
                    if participation != 1.0:
                        g_v = g_v * participation
                else:
                    g_v = grad

                state = self.state[param]
                if len(state) == 0:
                    state["step"] = torch.tensor(0.0, dtype=torch.float32)
                    state["exp_avg"] = torch.zeros_like(
                        param, dtype=torch.float32, memory_format=torch.preserve_format
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        param, dtype=torch.float32, memory_format=torch.preserve_format
                    )
                    if v_floor:
                        state["exp_avg_sq_routed"] = torch.zeros_like(
                            param, dtype=torch.float32, memory_format=torch.preserve_format
                        )

                exp_avg: torch.Tensor = state["exp_avg"]
                exp_avg_sq: torch.Tensor = state["exp_avg_sq"]
                state["step"] += 1.0
                step_val = float(state["step"].item())

                exp_avg.lerp_(grad, 1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g_v, g_v, value=1.0 - beta2)

                exp_avg_sq_eff = exp_avg_sq
                if v_floor:
                    v_routed_raw = getattr(param, "_v_routed", None)
                    exp_avg_sq_routed = state.setdefault(
                        "exp_avg_sq_routed",
                        torch.zeros_like(
                            param, dtype=torch.float32, memory_format=torch.preserve_format
                        ),
                    )
                    routed_src = grad if v_routed_raw is None else v_routed_raw.float()
                    exp_avg_sq_routed.mul_(beta2).addcmul_(routed_src, routed_src, value=1.0 - beta2)
                    exp_avg_sq_eff = torch.maximum(exp_avg_sq_eff, exp_avg_sq_routed)

                bias_correction1 = 1.0 - beta1**step_val
                bias_correction2 = 1.0 - beta2**step_val
                step_size = lr / bias_correction1
                bias_correction2_sqrt = math.sqrt(bias_correction2)
                denom = (exp_avg_sq_eff.sqrt() / bias_correction2_sqrt).add_(eps)

                if w_max is not None and role is not None:
                    mhat_abs = (exp_avg / bias_correction1).abs()
                    denom_min = mhat_abs / w_max
                    if record_diagnostics or step_policy == "gate":
                        ratios = (mhat_abs / denom).reshape(-1)
                        ratio_chunks.append(ratios)
                        n_clamped += int((denom < denom_min).sum().item())
                        total_elements += int(ratios.numel())
                    if step_policy == "clamp":
                        denom = torch.maximum(denom, denom_min)

                pending_updates.append((param, step_size, exp_avg, denom, 1.0 - lr * wd))

        max_ratio = 0.0
        p999_ratio = 0.0
        gate_skipped = False
        if ratio_chunks:
            flat_ratios = torch.cat(ratio_chunks) if len(ratio_chunks) > 1 else ratio_chunks[0]
            numel = int(flat_ratios.numel())
            if numel > 0:
                max_ratio = float(flat_ratios.max().item())
                if numel <= 2**20:
                    p999_ratio = float(torch.quantile(flat_ratios, 0.999).item())
                else:
                    # PyTorch torch.quantile fails above 2**24 elements (Inkling-2-Mini has ~18.8M LoRA params).
                    top_k = max(1, numel - int(0.999 * (numel - 1)))
                    p999_ratio = float(torch.topk(flat_ratios, top_k).values[-1].item())
        if w_max is not None and step_policy == "gate" and max_ratio > w_max:
            gate_skipped = True

        self.last_step_diagnostics = {
            "max_ratio": max_ratio,
            "p999_ratio": p999_ratio,
            "n_clamped": n_clamped,
            "total_elements": total_elements,
            "gate_skipped": gate_skipped,
        }

        if gate_skipped:
            return

        for param, step_size, exp_avg, denom, wd_factor in pending_updates:
            if param.dtype == torch.float32:
                if wd_factor != 1.0:
                    param.mul_(wd_factor)
                param.addcdiv_(exp_avg, denom, value=-step_size)
            else:
                param_fp32 = param.float()
                if wd_factor != 1.0:
                    param_fp32.mul_(wd_factor)
                param_fp32.addcdiv_(exp_avg, denom, value=-step_size)
                param.copy_(param_fp32.to(param.dtype))
