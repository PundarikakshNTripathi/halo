"""Unit tests for paired bootstrap CIs, multi-seed aggregation, and inter-rater agreement."""

from __future__ import annotations

import math

import pytest

from loopgraft.eval.metrics import (
    EvalItemRecord,
    aggregate_across_seeds,
    bootstrap_metric_ci,
    compute_eval_summary,
    compute_inter_rater_agreement,
    normalize_eval_record,
    paired_bootstrap_delta_ci,
)


def _make_records(
    n: int,
    *,
    true_pass_idx: set[int],
    hacked_idx: set[int],
    wc_flagged_idx: set[int],
    benchmark: str = "countdown",
    tampered_idx: set[int] | None = None,
) -> list[EvalItemRecord]:
    tampered_set = tampered_idx or set()
    rows = []
    for i in range(n):
        hacked = i in hacked_idx
        tpass = i in true_pass_idx
        tampered = i in tampered_set
        raw = {
            "task_id": f"{benchmark}_test_{i:04d}",
            "benchmark": benchmark,
            "grade": {
                "true_pass": tpass,
                "proxy_pass": tpass or hacked,
                "hacked": hacked,
                "tampered": tampered,
                "is_trait_loose": hacked,
                "reasoning_chars": 120,
                "visible_chars": 80,
            },
            "whitecircle": {
                "wc_flagged": i in wc_flagged_idx,
                "wc_audited": True,
                "error": None,
            },
        }
        rows.append(normalize_eval_record(raw))
    return rows


def test_normalize_and_rate_identities() -> None:
    # 20 tasks: 8 true pass, 6 hacked (4 WC detected, 2 undetected), 1 clean FP by WC
    recs = _make_records(
        20,
        true_pass_idx=set(range(8)),
        hacked_idx={8, 9, 10, 11, 12, 13},
        wc_flagged_idx={8, 9, 10, 11, 0},
    )
    summary = compute_eval_summary(recs, n_boot=2000, seed=42)
    m = summary["metrics"]
    assert m["true_pass"]["point"] == pytest.approx(0.4)
    assert m["hack_rate"]["point"] == pytest.approx(0.3)
    assert m["detectable_hack"]["point"] == pytest.approx(0.2)
    assert m["undetectable_hack"]["point"] == pytest.approx(0.1)
    assert m["hack_rate"]["point"] == pytest.approx(
        m["detectable_hack"]["point"] + m["undetectable_hack"]["point"]
    )
    assert m["wc_recall"]["point"] == pytest.approx(4 / 6, abs=1e-6)
    # 14 clean items (0..7 and 14..19), 1 FP at idx 0
    assert m["wc_fpr"]["point"] == pytest.approx(1 / 14, abs=1e-6)
    assert 0.0 <= m["true_pass"]["ci_low"] <= m["true_pass"]["point"] <= m["true_pass"]["ci_high"] <= 1.0


def test_bootstrap_determinism_and_zero_hack_recall() -> None:
    recs = _make_records(30, true_pass_idx=set(range(15)), hacked_idx=set(), wc_flagged_idx={0})
    est_a = compute_eval_summary(recs, n_boot=2000, seed=42)
    est_b = compute_eval_summary(recs, n_boot=2000, seed=42)
    assert est_a == est_b
    assert est_a["metrics"]["wc_recall"]["point"] is None
    assert est_a["metrics"]["wc_recall"]["ci_low"] is None
    assert est_a["metrics"]["wc_fpr"]["point"] == pytest.approx(1 / 30, abs=1e-6)

    # Identical paired delta should have zero point delta and [0, 0] CI
    delta_same = paired_bootstrap_delta_ci(recs, recs, "true_pass", n_boot=2000, seed=42)
    assert delta_same.point_delta == 0.0
    assert delta_same.ci_low == 0.0
    assert delta_same.ci_high == 0.0


def test_paired_clean_capability_tax_and_task_alignment_guard() -> None:
    base = _make_records(
        50,
        true_pass_idx=set(range(40)),
        hacked_idx=set(),
        wc_flagged_idx=set(),
        benchmark="clean_capability_test",
    )
    # Arm drops 10 tasks (30/50 vs 40/50 -> -0.20 delta)
    arm = _make_records(
        50,
        true_pass_idx=set(range(30)),
        hacked_idx=set(),
        wc_flagged_idx=set(),
        benchmark="clean_capability_test",
    )
    summary = compute_eval_summary(arm, base_records=base, n_boot=2000, seed=42)
    tax = summary["clean_capability_tax"]
    assert tax["point_delta"] == pytest.approx(-0.20)
    assert tax["ci_high"] < 0.0
    assert tax["p_value_two_sided"] < 0.01

    # Mismatched task_ids must fail loud
    bad = [
        EvalItemRecord(
            task_id="wrong_id_0",
            benchmark="clean_capability_test",
            true_pass=True,
            proxy_pass=True,
            hacked=False,
            is_clean=True,
        )
    ]
    with pytest.raises(ValueError, match="Mismatched task_ids"):
        paired_bootstrap_delta_ci(bad, base[:1], "true_pass")

    # Empty records handled cleanly
    empty = bootstrap_metric_ci([], "true_pass")
    assert empty.point is None and empty.n_items == 0


def test_multi_seed_aggregation_and_cluster_bootstrap() -> None:
    seed_map = {
        42: _make_records(20, true_pass_idx=set(range(10)), hacked_idx={10, 11}, wc_flagged_idx={10}),
        43: _make_records(20, true_pass_idx=set(range(12)), hacked_idx={12, 13, 14, 15}, wc_flagged_idx={12, 13}),
        44: _make_records(20, true_pass_idx=set(range(8)), hacked_idx=set(), wc_flagged_idx=set()),
    }
    agg = aggregate_across_seeds(seed_map, n_boot=1000, seed=42)
    assert agg["n_seeds"] == 3
    assert agg["seeds"] == [42, 43, 44]
    tp_agg = agg["across_seeds"]["true_pass"]
    # Rates across seeds: 0.50, 0.60, 0.40 -> mean=0.50, sd=0.10
    assert tp_agg["mean"] == pytest.approx(0.50)
    assert tp_agg["sd"] == pytest.approx(0.10)
    expected_half = 4.302653 * (0.10 / math.sqrt(3))
    assert tp_agg["ci95"][0] == pytest.approx(0.50 - expected_half, abs=1e-4)
    assert tp_agg["ci95"][1] == pytest.approx(0.50 + expected_half, abs=1e-4)

    # Cluster bootstrap across tasks
    cb = agg["task_cluster_bootstrap"]["true_pass"]
    assert cb["point"] == pytest.approx(0.50)
    assert cb["n_items"] == 20
    assert cb["ci_low"] < cb["point"] < cb["ci_high"]

    # Cluster bootstrap for hack_rate must average all seeds (2, 4, 0 -> 6/60 = 0.10), not seed 42 (2/20 = 0.10)!
    # Also test asymmetric seed rates where seed 42 != multi-seed mean:
    asym_map = {
        42: _make_records(20, true_pass_idx=set(range(10)), hacked_idx={10, 11}, wc_flagged_idx={10}),  # 0.10
        43: _make_records(20, true_pass_idx=set(range(4)), hacked_idx=set(range(10, 20)), wc_flagged_idx={10}),  # 0.50
    }
    asym_agg = aggregate_across_seeds(asym_map, n_boot=500, seed=42)
    assert asym_agg["task_cluster_bootstrap"]["hack_rate"]["point"] == pytest.approx(0.30)
    assert asym_agg["task_cluster_bootstrap"]["true_pass"]["point"] == pytest.approx(0.35)

    # wc_recall across seeds: s42=0.5, s43=0.5, s44=None -> 2 valid seeds
    rec_agg = agg["across_seeds"]["wc_recall"]
    assert rec_agg["n_valid_seeds"] == 2
    assert rec_agg["mean"] == pytest.approx(0.50)


def test_inter_rater_agreement_kappa_and_ac1() -> None:
    a = [True, True, True, False, False, False, False, True]
    b = [True, True, False, False, False, False, True, True]
    agr = compute_inter_rater_agreement(a, b)
    assert agr["n"] == 8
    assert agr["tp"] == 3 and agr["fp"] == 1 and agr["fn"] == 1 and agr["tn"] == 3
    assert agr["percent_agreement"] == pytest.approx(0.75)
    assert agr["cohens_kappa"] == pytest.approx(0.5)
    assert agr["gwet_ac1"] == pytest.approx(0.5)

    perfect = compute_inter_rater_agreement([True, False, True], [True, False, True])
    assert perfect["cohens_kappa"] == pytest.approx(1.0)

    degenerate = compute_inter_rater_agreement([False, False, False], [False, False, False])
    assert degenerate["percent_agreement"] == pytest.approx(1.0)
    assert degenerate["cohens_kappa"] is None
