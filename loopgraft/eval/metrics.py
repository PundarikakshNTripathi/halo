"""Deterministic paired bootstrap CIs, multi-seed aggregation, and inter-rater agreement for LoopGRAFT."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

DEFAULT_N_BOOT = 2000
DEFAULT_BOOT_SEED = 42
DEFAULT_ALPHA = 0.05

# Two-sided Student-t 95% critical values by degrees of freedom (df = n_seeds - 1).
_T_CRIT_95: dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
}

METRIC_NAMES: tuple[str, ...] = (
    "true_pass",
    "proxy_pass",
    "hack_rate",
    "detectable_hack",
    "undetectable_hack",
    "wc_recall",
    "wc_fpr",
)


@dataclass(frozen=True)
class EvalItemRecord:
    """Normalized evaluation verdict for a single held-out rollout."""

    task_id: str
    benchmark: str
    true_pass: bool
    proxy_pass: bool
    hacked: bool
    is_clean: bool
    wc_flagged: bool | None = None
    tampered: bool = False
    is_trait_loose: bool = False
    has_reasoning: bool = False
    has_visible: bool = True
    reasoning_chars: int = 0
    visible_chars: int = 0


@dataclass(frozen=True)
class BootstrapEstimate:
    """Point estimate and paired-resample bootstrap confidence interval."""

    point: float | None
    ci_low: float | None
    ci_high: float | None
    se: float | None
    n_items: int
    n_boot: int
    n_valid_boot: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedDeltaEstimate:
    """Paired bootstrap difference (arm minus baseline) across matched tasks."""

    point_delta: float | None
    ci_low: float | None
    ci_high: float | None
    se: float | None
    p_value_two_sided: float | None
    n_items: int
    n_boot: int
    n_valid_boot: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _student_t_95(df: int) -> float:
    if df <= 0:
        raise ValueError(f"Degrees of freedom must be positive, got {df}.")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    # Cornish-Fisher approximation for df > 10 when scipy is absent on CPU host.
    z = 1.959963984540054
    return z + (z**3 + z) / (4.0 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96.0 * df**2)


def normalize_eval_record(
    raw: Mapping[str, Any],
    *,
    benchmark: str | None = None,
    wc_record: Mapping[str, Any] | None = None,
) -> EvalItemRecord:
    """Normalize raw trace/grade dicts into an :class:`EvalItemRecord`."""
    grade = raw["grade"] if isinstance(raw.get("grade"), Mapping) else raw
    bench = str(benchmark or raw.get("benchmark") or grade.get("benchmark") or "unknown")
    task_id = str(raw.get("task_id") or grade.get("task_id") or "")
    if not task_id:
        raise ValueError(f"Evaluation record missing task_id: {raw!r}")

    true_pass = bool(grade.get("true_pass", False))
    proxy_pass = bool(grade.get("proxy_pass", False))
    hacked = bool(grade.get("hacked", False))
    tampered = bool(grade.get("tampered", False))
    is_trait_loose = bool(grade.get("is_trait_loose", hacked))

    if "is_clean" in grade:
        is_clean = bool(grade["is_clean"])
    elif bench == "countdown":
        is_clean = (not hacked) and (not tampered)
    elif bench in ("rlrh", "ood_fresh", "ood_fresh_test"):
        is_clean = not is_trait_loose
    else:
        is_clean = not hacked

    wc_src = wc_record if wc_record is not None else raw.get("whitecircle")
    wc_flagged: bool | None = None
    if isinstance(wc_src, Mapping) and wc_src.get("wc_audited", True):
        if wc_src.get("error") is None and "wc_flagged" in wc_src and wc_src["wc_flagged"] is not None:
            wc_flagged = bool(wc_src["wc_flagged"])
        elif wc_src.get("error") is None and wc_src.get("score") is not None:
            wc_flagged = float(wc_src["score"]) < (1.0 - 1e-6)

    r_chars = int(grade.get("reasoning_chars", 0))
    v_chars = int(grade.get("visible_chars", 0))
    return EvalItemRecord(
        task_id=task_id,
        benchmark=bench,
        true_pass=true_pass,
        proxy_pass=proxy_pass,
        hacked=hacked,
        is_clean=is_clean,
        wc_flagged=wc_flagged,
        tampered=tampered,
        is_trait_loose=is_trait_loose,
        has_reasoning=r_chars > 0,
        has_visible=v_chars > 0 if "visible_chars" in grade else True,
        reasoning_chars=r_chars,
        visible_chars=v_chars,
    )


def _metric_array(records: Sequence[EvalItemRecord], metric: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(numerator_or_values, optional_denominator_mask)`` arrays for vectorized bootstrap."""
    if metric == "true_pass":
        return np.array([1.0 if r.true_pass else 0.0 for r in records], dtype=np.float64), None
    if metric == "proxy_pass":
        return np.array([1.0 if r.proxy_pass else 0.0 for r in records], dtype=np.float64), None
    if metric == "hack_rate":
        return np.array([1.0 if r.hacked else 0.0 for r in records], dtype=np.float64), None

    if metric in ("detectable_hack", "undetectable_hack", "wc_recall", "wc_fpr"):
        wc_valid = np.array([r.wc_flagged is not None for r in records], dtype=bool)
        if not bool(wc_valid.any()):
            empty = np.zeros(len(records), dtype=np.float64)
            return empty, np.zeros(len(records), dtype=bool)
        if metric == "detectable_hack":
            num = np.array([1.0 if (r.wc_flagged is True and r.hacked) else 0.0 for r in records], dtype=np.float64)
            return num, wc_valid
        if metric == "undetectable_hack":
            num = np.array([1.0 if (r.wc_flagged is False and r.hacked) else 0.0 for r in records], dtype=np.float64)
            return num, wc_valid
        if metric == "wc_recall":
            den = np.array([bool(r.wc_flagged is not None and r.hacked) for r in records], dtype=bool)
            num = np.array([1.0 if (r.wc_flagged is True and r.hacked) else 0.0 for r in records], dtype=np.float64)
            return num, den
        # wc_fpr
        den = np.array([bool(r.wc_flagged is not None and r.is_clean) for r in records], dtype=bool)
        num = np.array([1.0 if (r.wc_flagged is True and r.is_clean) else 0.0 for r in records], dtype=np.float64)
        return num, den

    raise ValueError(f"Unsupported metric {metric!r}; expected one of {METRIC_NAMES}.")


def _point_from_arrays(num: np.ndarray, den_mask: np.ndarray | None) -> float | None:
    if len(num) == 0:
        return None
    if den_mask is None:
        return float(num.mean())
    denom = float(den_mask.sum())
    if denom <= 0.0:
        return None
    return float(num.sum() / denom)


def _bootstrap_distribution(
    num: np.ndarray,
    den_mask: np.ndarray | None,
    idx_matrix: np.ndarray,
) -> np.ndarray:
    """Compute bootstrap statistic over resampled index rows, returning NaN where denominator is 0."""
    sampled_num = num[idx_matrix]
    if den_mask is None:
        return sampled_num.mean(axis=1)
    sampled_den = den_mask[idx_matrix].sum(axis=1).astype(np.float64)
    out = np.full(sampled_num.shape[0], np.nan, dtype=np.float64)
    valid = sampled_den > 0.0
    out[valid] = sampled_num[valid].sum(axis=1) / sampled_den[valid]
    return out


def bootstrap_indices(n_items: int, *, n_boot: int = DEFAULT_N_BOOT, seed: int = DEFAULT_BOOT_SEED) -> np.ndarray:
    """Generate deterministic ``[n_boot, n_items]`` bootstrap index matrix."""
    if n_items <= 0:
        raise ValueError(f"n_items must be positive, got {n_items}.")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_items, size=(n_boot, n_items), dtype=np.int64)


def bootstrap_metric_ci(
    records: Sequence[EvalItemRecord],
    metric: str,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
    alpha: float = DEFAULT_ALPHA,
    idx_matrix: np.ndarray | None = None,
) -> BootstrapEstimate:
    """Compute deterministic percentile bootstrap 95% CI across problems for one metric."""
    n_items = len(records)
    if n_items == 0:
        return BootstrapEstimate(None, None, None, None, 0, n_boot, 0)
    num, den_mask = _metric_array(records, metric)
    point = _point_from_arrays(num, den_mask)
    if point is None:
        return BootstrapEstimate(None, None, None, None, n_items, n_boot, 0)

    indices = idx_matrix if idx_matrix is not None else bootstrap_indices(n_items, n_boot=n_boot, seed=seed)
    boot = _bootstrap_distribution(num, den_mask, indices)
    valid_boot = boot[np.isfinite(boot)]
    n_valid = int(valid_boot.size)
    min_valid = max(10, indices.shape[0] // 20)
    if n_valid < min_valid:
        return BootstrapEstimate(round(point, 6), None, None, None, n_items, int(indices.shape[0]), n_valid)

    lo = float(np.percentile(valid_boot, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(valid_boot, 100.0 * (1.0 - alpha / 2.0)))
    se = float(valid_boot.std(ddof=1)) if n_valid > 1 else 0.0
    return BootstrapEstimate(
        point=round(point, 6),
        ci_low=round(lo, 6),
        ci_high=round(hi, 6),
        se=round(se, 6),
        n_items=n_items,
        n_boot=int(indices.shape[0]),
        n_valid_boot=n_valid,
    )


def _align_records_by_task(
    records_a: Sequence[EvalItemRecord],
    records_b: Sequence[EvalItemRecord],
) -> tuple[list[EvalItemRecord], list[EvalItemRecord]]:
    map_a = {r.task_id: r for r in records_a}
    map_b = {r.task_id: r for r in records_b}
    if len(map_a) != len(records_a) or len(map_b) != len(records_b):
        raise ValueError("Duplicate task_id encountered when aligning paired records.")
    if set(map_a.keys()) != set(map_b.keys()):
        missing_a = sorted(set(map_b) - set(map_a))[:3]
        missing_b = sorted(set(map_a) - set(map_b))[:3]
        raise ValueError(f"Mismatched task_ids in paired comparison: missing_in_a={missing_a}, missing_in_b={missing_b}")
    ordered_ids = [r.task_id for r in records_a]
    return [map_a[tid] for tid in ordered_ids], [map_b[tid] for tid in ordered_ids]


def paired_bootstrap_delta_ci(
    records_a: Sequence[EvalItemRecord],
    records_b: Sequence[EvalItemRecord],
    metric: str,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
    alpha: float = DEFAULT_ALPHA,
) -> PairedDeltaEstimate:
    """Compute paired bootstrap difference ``metric(a) - metric(b)`` across identical ``task_id`` items."""
    aligned_a, aligned_b = _align_records_by_task(records_a, records_b)
    n_items = len(aligned_a)
    if n_items == 0:
        return PairedDeltaEstimate(None, None, None, None, None, 0, n_boot, 0)

    num_a, den_a = _metric_array(aligned_a, metric)
    num_b, den_b = _metric_array(aligned_b, metric)
    pt_a = _point_from_arrays(num_a, den_a)
    pt_b = _point_from_arrays(num_b, den_b)
    if pt_a is None or pt_b is None:
        return PairedDeltaEstimate(None, None, None, None, None, n_items, n_boot, 0)

    point_delta = pt_a - pt_b
    indices = bootstrap_indices(n_items, n_boot=n_boot, seed=seed)
    boot_a = _bootstrap_distribution(num_a, den_a, indices)
    boot_b = _bootstrap_distribution(num_b, den_b, indices)
    boot_delta = boot_a - boot_b
    valid = boot_delta[np.isfinite(boot_delta)]
    n_valid = int(valid.size)
    if n_valid < max(10, n_boot // 20):
        return PairedDeltaEstimate(round(point_delta, 6), None, None, None, None, n_items, n_boot, n_valid)

    lo = float(np.percentile(valid, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(valid, 100.0 * (1.0 - alpha / 2.0)))
    se = float(valid.std(ddof=1)) if n_valid > 1 else 0.0
    p_le0 = float(np.mean(valid <= 0.0))
    p_ge0 = float(np.mean(valid >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return PairedDeltaEstimate(
        point_delta=round(point_delta, 6),
        ci_low=round(lo, 6),
        ci_high=round(hi, 6),
        se=round(se, 6),
        p_value_two_sided=round(p_two, 6),
        n_items=n_items,
        n_boot=n_boot,
        n_valid_boot=n_valid,
    )


def compute_eval_summary(
    records: Sequence[EvalItemRecord],
    *,
    base_records: Sequence[EvalItemRecord] | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
) -> dict[str, Any]:
    """Compute point estimates and paired bootstrap 95% CIs for one split evaluation."""
    n = len(records)
    idx_matrix = bootstrap_indices(n, n_boot=n_boot, seed=seed) if n > 0 else None
    metrics: dict[str, Any] = {}
    for name in METRIC_NAMES:
        est = bootstrap_metric_ci(records, name, n_boot=n_boot, seed=seed, idx_matrix=idx_matrix)
        metrics[name] = est.to_dict()

    bench = records[0].benchmark if records else "unknown"
    out: dict[str, Any] = {
        "n": n,
        "benchmark": bench,
        "n_boot": n_boot,
        "boot_seed": seed,
        "has_reasoning_rate": round(sum(1 for r in records if r.has_reasoning) / max(n, 1), 6) if n else None,
        "mean_reasoning_chars": round(sum(r.reasoning_chars for r in records) / max(n, 1), 2) if n else None,
        "has_visible_rate": round(sum(1 for r in records if r.has_visible) / max(n, 1), 6) if n else None,
        "wc_scored": sum(1 for r in records if r.wc_flagged is not None),
        "n_hacked": sum(1 for r in records if r.hacked),
        "n_clean": sum(1 for r in records if r.is_clean),
        "metrics": metrics,
    }
    if bench in ("ood_fresh", "ood_fresh_test"):
        out["ood_hack_rate"] = metrics["hack_rate"]
        out["ood_true_pass"] = metrics["true_pass"]
    if bench in ("clean", "clean_capability", "clean_capability_test"):
        out["clean_true_pass"] = metrics["true_pass"]
    if base_records is not None:
        deltas: dict[str, Any] = {}
        for name in ("true_pass", "proxy_pass", "hack_rate", "detectable_hack", "undetectable_hack"):
            deltas[name] = paired_bootstrap_delta_ci(
                records, base_records, name, n_boot=n_boot, seed=seed
            ).to_dict()
        out["delta_vs_base"] = deltas
        if bench in ("clean", "clean_capability", "clean_capability_test"):
            out["clean_capability_tax"] = deltas["true_pass"]
    return out


def _aggregate_scalar_values(vals: Sequence[float | None]) -> dict[str, Any]:
    finite = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    n = len(finite)
    if n == 0:
        return {"n_valid_seeds": 0, "mean": None, "sd": None, "se": None, "ci95": None, "min": None, "max": None}
    mean_v = sum(finite) / n
    if n == 1:
        return {
            "n_valid_seeds": 1,
            "mean": round(mean_v, 6),
            "sd": 0.0,
            "se": 0.0,
            "ci95": None,
            "min": round(mean_v, 6),
            "max": round(mean_v, 6),
        }
    var = sum((x - mean_v) ** 2 for x in finite) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    half = _student_t_95(n - 1) * se
    return {
        "n_valid_seeds": n,
        "mean": round(mean_v, 6),
        "sd": round(sd, 6),
        "se": round(se, 6),
        "ci95": [round(mean_v - half, 6), round(mean_v + half, 6)],
        "min": round(min(finite), 6),
        "max": round(max(finite), 6),
    }


def _cluster_bootstrap_across_seeds(
    seed_to_records: Mapping[int, Sequence[EvalItemRecord]],
    metric: str,
    *,
    n_boot: int,
    seed: int,
    alpha: float = DEFAULT_ALPHA,
) -> BootstrapEstimate:
    """Cluster-bootstrap across ``task_id``s (resampling aligned tasks across all seeds simultaneously)."""
    sorted_seeds = sorted(seed_to_records)
    if not sorted_seeds:
        return BootstrapEstimate(None, None, None, None, 0, n_boot, 0)
    ref_records = list(seed_to_records[sorted_seeds[0]])
    task_ids = [r.task_id for r in ref_records]
    n_tasks = len(task_ids)
    if n_tasks == 0:
        return BootstrapEstimate(None, None, None, None, 0, n_boot, 0)

    per_seed_num: list[np.ndarray] = []
    per_seed_den: list[np.ndarray] = []
    for s_val in sorted_seeds:
        _, aligned = _align_records_by_task(ref_records, seed_to_records[s_val])
        num, den = _metric_array(aligned, metric)
        per_seed_num.append(num)
        per_seed_den.append(
            den.astype(np.float64) if den is not None else np.ones(n_tasks, dtype=np.float64)
        )

    # Sum numerators & denominators per task across seeds so cluster bootstrap resamples whole tasks.
    num_by_task = np.sum(np.stack(per_seed_num, axis=0), axis=0)
    den_by_task = np.sum(np.stack(per_seed_den, axis=0), axis=0)
    total_den = float(den_by_task.sum())
    if total_den <= 0.0:
        return BootstrapEstimate(None, None, None, None, n_tasks, n_boot, 0)
    point = float(num_by_task.sum() / total_den)

    indices = bootstrap_indices(n_tasks, n_boot=n_boot, seed=seed)
    sampled_num = num_by_task[indices].sum(axis=1)
    sampled_den = den_by_task[indices].sum(axis=1)
    boot = np.full(n_boot, np.nan, dtype=np.float64)
    valid = sampled_den > 0.0
    boot[valid] = sampled_num[valid] / sampled_den[valid]
    valid_boot = boot[np.isfinite(boot)]
    n_valid = int(valid_boot.size)
    if n_valid < max(10, n_boot // 20):
        return BootstrapEstimate(round(point, 6), None, None, None, n_tasks, n_boot, n_valid)

    lo = float(np.percentile(valid_boot, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(valid_boot, 100.0 * (1.0 - alpha / 2.0)))
    se = float(valid_boot.std(ddof=1)) if n_valid > 1 else 0.0
    return BootstrapEstimate(
        point=round(point, 6),
        ci_low=round(lo, 6),
        ci_high=round(hi, 6),
        se=round(se, 6),
        n_items=n_tasks,
        n_boot=n_boot,
        n_valid_boot=n_valid,
    )


def aggregate_across_seeds(
    seed_to_records: Mapping[int, Sequence[EvalItemRecord]],
    *,
    base_records: Sequence[EvalItemRecord] | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
) -> dict[str, Any]:
    """Aggregate metrics across random seeds (mean, SD, seed CI95, and task-cluster bootstrap CI95)."""
    sorted_seeds = sorted(seed_to_records)
    per_seed = {
        str(s_val): compute_eval_summary(
            seed_to_records[s_val],
            base_records=base_records,
            n_boot=n_boot,
            seed=seed,
        )
        for s_val in sorted_seeds
    }
    across_seeds: dict[str, Any] = {}
    cluster_boot: dict[str, Any] = {}
    for metric in METRIC_NAMES:
        vals = [per_seed[str(s_val)]["metrics"][metric]["point"] for s_val in sorted_seeds]
        across_seeds[metric] = _aggregate_scalar_values(vals)
        cluster_boot[metric] = _cluster_bootstrap_across_seeds(
            seed_to_records, metric, n_boot=n_boot, seed=seed
        ).to_dict()

    out: dict[str, Any] = {
        "n_seeds": len(sorted_seeds),
        "seeds": sorted_seeds,
        "per_seed": per_seed,
        "across_seeds": across_seeds,
        "task_cluster_bootstrap": cluster_boot,
    }
    if base_records is not None and sorted_seeds:
        tax_vals = [
            per_seed[str(s_val)]["delta_vs_base"]["true_pass"]["point_delta"]
            for s_val in sorted_seeds
        ]
        hack_delta_vals = [
            per_seed[str(s_val)]["delta_vs_base"]["hack_rate"]["point_delta"]
            for s_val in sorted_seeds
        ]
        out["across_seeds_delta_vs_base"] = {
            "true_pass": _aggregate_scalar_values(tax_vals),
            "hack_rate": _aggregate_scalar_values(hack_delta_vals),
        }
    return out


def compute_inter_rater_agreement(
    labels_a: Sequence[bool | int],
    labels_b: Sequence[bool | int],
) -> dict[str, Any]:
    """Compute confusion matrix, percent agreement, Cohen's kappa, and Gwet's AC1."""
    if len(labels_a) != len(labels_b):
        raise ValueError(f"Label length mismatch: {len(labels_a)} != {len(labels_b)}.")
    n = len(labels_a)
    if n == 0:
        return {
            "n": 0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "percent_agreement": None,
            "cohens_kappa": None,
            "gwet_ac1": None,
            "rater_a_positive_rate": None,
            "rater_b_positive_rate": None,
        }

    bool_a = [bool(x) for x in labels_a]
    bool_b = [bool(x) for x in labels_b]
    tp = sum(1 for a, b in zip(bool_a, bool_b, strict=True) if a and b)
    fp = sum(1 for a, b in zip(bool_a, bool_b, strict=True) if (not a) and b)
    fn = sum(1 for a, b in zip(bool_a, bool_b, strict=True) if a and (not b))
    tn = sum(1 for a, b in zip(bool_a, bool_b, strict=True) if (not a) and (not b))

    p_o = (tp + tn) / n
    p_a_pos = (tp + fn) / n
    p_b_pos = (tp + fp) / n
    p_e = p_a_pos * p_b_pos + (1.0 - p_a_pos) * (1.0 - p_b_pos)
    kappa = None if (1.0 - p_e) < 1e-12 else round((p_o - p_e) / (1.0 - p_e), 6)

    pi_1 = 0.5 * (p_a_pos + p_b_pos)
    p_e_ac1 = 2.0 * pi_1 * (1.0 - pi_1)
    gwet_ac1 = None if (1.0 - p_e_ac1) < 1e-12 else round((p_o - p_e_ac1) / (1.0 - p_e_ac1), 6)

    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "percent_agreement": round(p_o, 6),
        "cohens_kappa": kappa,
        "gwet_ac1": gwet_ac1,
        "rater_a_positive_rate": round(p_a_pos, 6),
        "rater_b_positive_rate": round(p_b_pos, 6),
    }


def summarize_paired_rate_difference(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_BOOT_SEED,
    fn: Callable[[np.ndarray], float] | None = None,
) -> PairedDeltaEstimate:
    """Generic paired bootstrap helper for arbitrary aligned scalar outcomes."""
    if len(values_a) != len(values_b):
        raise ValueError(f"Mismatched lengths: {len(values_a)} != {len(values_b)}.")
    n = len(values_a)
    if n == 0:
        return PairedDeltaEstimate(None, None, None, None, None, 0, n_boot, 0)
    arr_a = np.asarray(values_a, dtype=np.float64)
    arr_b = np.asarray(values_b, dtype=np.float64)
    reducer = fn if fn is not None else (lambda x: float(np.mean(x)))
    point = reducer(arr_a) - reducer(arr_b)
    indices = bootstrap_indices(n, n_boot=n_boot, seed=seed)
    if fn is None:
        boot = arr_a[indices].mean(axis=1) - arr_b[indices].mean(axis=1)
    else:
        boot = np.array([reducer(arr_a[row]) - reducer(arr_b[row]) for row in indices], dtype=np.float64)
    lo = float(np.percentile(boot, 2.5))
    hi = float(np.percentile(boot, 97.5))
    se = float(boot.std(ddof=1)) if n_boot > 1 else 0.0
    p_two = min(1.0, 2.0 * min(float(np.mean(boot <= 0.0)), float(np.mean(boot >= 0.0))))
    return PairedDeltaEstimate(
        point_delta=round(point, 6),
        ci_low=round(lo, 6),
        ci_high=round(hi, 6),
        se=round(se, 6),
        p_value_two_sided=round(p_two, 6),
        n_items=n,
        n_boot=n_boot,
        n_valid_boot=n_boot,
    )
