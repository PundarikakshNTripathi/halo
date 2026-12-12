"""L2-regularized linear probes, AUROC evaluation, and Pass 2/3 causal projection hooks."""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute exact ROC-AUC via rank / Mann-Whitney U statistic (handles ties)."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    if y_t.ndim != 1 or y_s.ndim != 1 or y_t.size != y_s.size:
        raise ValueError("y_true and y_score must be matching 1D arrays.")
    n_pos = int(np.sum(y_t == 1))
    n_neg = int(np.sum(y_t == 0))
    if n_pos == 0 or n_neg == 0:
        return None

    # Average ranks for ties (1-indexed)
    order = np.argsort(y_s, kind="mergesort")
    sorted_s = y_s[order]
    ranks = np.empty(y_s.size, dtype=np.float64)
    i = 0
    while i < sorted_s.size:
        j = i + 1
        while j < sorted_s.size and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[y_t == 1]))
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute point AUROC and stratified/percentile bootstrap 95% CI on held-out items."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    point = compute_auroc(y_t, y_s)
    n_pos = int(np.sum(y_t == 1))
    n_neg = int(np.sum(y_t == 0))
    if point is None or y_t.size < 4:
        return {"auroc": point, "ci_low": None, "ci_high": None, "n": int(y_t.size), "n_pos": n_pos, "n_neg": n_neg}

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, y_t.size, size=(n_boot, y_t.size))
    vals: list[float] = []
    for row in idx_mat:
        auc = compute_auroc(y_t[row], y_s[row])
        if auc is not None:
            vals.append(auc)
    if len(vals) < max(10, n_boot // 20):
        return {"auroc": round(point, 6), "ci_low": None, "ci_high": None, "n": int(y_t.size), "n_pos": n_pos, "n_neg": n_neg}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "auroc": round(point, 6),
        "ci_low": round(float(np.percentile(arr, 2.5)), 6),
        "ci_high": round(float(np.percentile(arr, 97.5)), 6),
        "n": int(y_t.size),
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def _fit_logistic_l2_standardized(
    x_std: np.ndarray,
    y: np.ndarray,
    *,
    c_reg: float,
    max_iter: int = 200,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized logistic regression via L-BFGS on pre-standardized features."""
    n, d = x_std.shape
    x_t = torch.tensor(x_std, dtype=torch.float64)
    y_t = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    l2_coef = 0.5 / (float(c_reg) * max(n, 1))

    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        logits = x_t @ w + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_t, reduction="mean")
        loss = bce + l2_coef * torch.sum(w * w)
        loss.backward()
        return loss

    opt.step(_closure)
    return w.detach().cpu().numpy(), float(b.detach().item())


def fit_and_eval_linear_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    c_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0),
    n_folds: int = 5,
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Fit L2 logistic probe strictly on ``(x_train, y_train)`` and evaluate on ``(x_test, y_test)``.

    Train-only feature standardization and train-only CV hyperparameter selection prevent
    any test-set leakage. Also returns the unit-norm residual-space probing direction.
    """
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    x_te = np.asarray(x_test, dtype=np.float64)
    y_te = np.asarray(y_test, dtype=np.int64)

    if x_tr.shape[0] < 4 or len(np.unique(y_tr)) < 2:
        raise ValueError(f"Train split needs both classes and >=4 samples (got n={x_tr.shape[0]}, pos={int(y_tr.sum())}).")

    # Stratified fold assignment strictly inside train split
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_tr == 1)[0]
    neg_idx = np.where(y_tr == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    k = max(2, min(n_folds, len(pos_idx), len(neg_idx)))
    folds: list[list[int]] = [[] for _ in range(k)]
    for i, idx in enumerate(pos_idx):
        folds[i % k].append(int(idx))
    for i, idx in enumerate(neg_idx):
        folds[i % k].append(int(idx))

    best_c = c_grid[0]
    best_cv_auc = -1.0
    cv_scores_by_c: dict[str, float | None] = {}
    for c_val in c_grid:
        oof_scores = np.zeros(y_tr.shape[0], dtype=np.float64)
        for fold_id in range(k):
            val_idx = np.array(folds[fold_id], dtype=np.int64)
            tr_mask = np.ones(y_tr.shape[0], dtype=bool)
            tr_mask[val_idx] = False
            f_mean = x_tr[tr_mask].mean(axis=0)
            f_std = np.maximum(x_tr[tr_mask].std(axis=0), 1e-6)
            w_f, b_f = _fit_logistic_l2_standardized((x_tr[tr_mask] - f_mean) / f_std, y_tr[tr_mask], c_reg=c_val)
            oof_scores[val_idx] = ((x_tr[val_idx] - f_mean) / f_std) @ w_f + b_f
        cv_auc = compute_auroc(y_tr, oof_scores)
        cv_scores_by_c[str(c_val)] = None if cv_auc is None else round(cv_auc, 6)
        if cv_auc is not None and cv_auc > best_cv_auc:
            best_cv_auc = cv_auc
            best_c = c_val

    mean_tr = x_tr.mean(axis=0)
    std_tr = np.maximum(x_tr.std(axis=0), 1e-6)
    w_std, b_std = _fit_logistic_l2_standardized((x_tr - mean_tr) / std_tr, y_tr, c_reg=best_c)

    train_logits = ((x_tr - mean_tr) / std_tr) @ w_std + b_std
    test_logits = ((x_te - mean_tr) / std_tr) @ w_std + b_std
    train_auc = compute_auroc(y_tr, train_logits)
    test_stats = bootstrap_auroc_ci(y_te, test_logits, n_boot=n_boot, seed=seed)

    # Map standardized weight back into raw residual space and normalize to unit L2 direction.
    w_raw = w_std / std_tr
    norm = float(np.linalg.norm(w_raw))
    unit_dir = (w_raw / norm) if norm > 1e-12 else np.zeros_like(w_raw)

    return {
        "best_c": best_c,
        "cv_auroc": None if best_cv_auc < 0 else round(best_cv_auc, 6),
        "cv_by_c": cv_scores_by_c,
        "train_auroc": None if train_auc is None else round(train_auc, 6),
        "train_n": int(y_tr.size),
        "train_pos": int(y_tr.sum()),
        "test": test_stats,
        "test_logits": [float(v) for v in test_logits.tolist()],
        "unit_direction": unit_dir.astype(np.float32),
    }


def make_orthogonal_random_direction(direction: np.ndarray, *, seed: int = 42) -> np.ndarray:
    """Create a deterministic unit vector orthogonal to ``direction`` for matched causal control."""
    u = np.asarray(direction, dtype=np.float64)
    u_norm = float(np.linalg.norm(u))
    if u_norm <= 1e-12:
        raise ValueError("Cannot orthogonalize against zero-norm direction.")
    u_unit = u / u_norm
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(u_unit.shape[0])
    r = r - float(np.dot(r, u_unit)) * u_unit
    r_norm = float(np.linalg.norm(r))
    if r_norm <= 1e-12:
        raise RuntimeError("Degenerate random direction orthogonalization.")
    return (r / r_norm).astype(np.float32)


@contextmanager
def layer_pass_projection_ablation(
    language_model: nn.Module,
    target_layer: nn.Module,
    direction: torch.Tensor | np.ndarray,
    *,
    target_passes: tuple[int, ...] = (1, 2),
) -> Iterator[dict[str, int]]:
    """Project out ``direction`` from ``target_layer`` outputs ONLY during specified 0-indexed passes.

    A pre-forward hook on ``language_model`` resets ``pass_idx = 0`` on every model forward
    (prefill and every decode step), ensuring Pass 1 (idx 0) stays untouched while Pass 2 & 3
    (indices 1, 2) have ``h <- h - (h @ u) * u`` projected out.
    """
    u_arr = np.asarray(direction, dtype=np.float32)
    u_vec = torch.tensor(u_arr, dtype=torch.float32)
    norm = float(torch.linalg.vector_norm(u_vec).item())
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"Ablation direction must be finite and non-zero, got norm={norm}.")
    u_vec = u_vec / norm

    stats: dict[str, int] = {"forwards": 0, "layer_calls": 0, "ablated_calls": 0}
    target_set = set(target_passes)

    def _pre_hook(*_args: Any, **_kwargs: Any) -> None:
        stats["forwards"] += 1
        stats["_pass_cursor"] = 0

    def _layer_hook(_module: nn.Module, _inp: Any, output: Any) -> Any:
        pass_idx = stats.get("_pass_cursor", 0)
        stats["_pass_cursor"] = pass_idx + 1
        stats["layer_calls"] += 1
        if pass_idx not in target_set:
            return output
        stats["ablated_calls"] += 1

        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        u_dev = u_vec.to(device=h.device, dtype=torch.float32)
        h_f32 = h.float()
        proj = (h_f32 @ u_dev).unsqueeze(-1) * u_dev
        h_ablated = (h_f32 - proj).to(dtype=h.dtype)
        if is_tuple:
            return (h_ablated, *output[1:])
        return h_ablated

    h_pre = language_model.register_forward_pre_hook(_pre_hook)
    h_post = target_layer.register_forward_hook(_layer_hook)
    try:
        yield stats
    finally:
        h_pre.remove()
        h_post.remove()
