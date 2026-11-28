import math

import pytest

from detassure import budget, data, metrics, model, split


def test_metrics_on_known_example():
    y = [1, 0, 1, 0, 0, 1]
    s = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
    assert metrics.precision_at_k(y, s, 1) == 1.0
    assert metrics.precision_at_k(y, s, 2) == 0.5
    # AP = (1/1 + 2/3 + 3/6) / 3
    assert math.isclose(metrics.average_precision(y, s), (1 + 2 / 3 + 0.5) / 3)
    p = metrics.at_threshold(y, s, 0.5)
    assert (p["tp"], p["fp"], p["fn"], p["tn"]) == (2, 1, 1, 2)
    assert math.isclose(p["precision"], 2 / 3) and math.isclose(p["recall"], 2 / 3)


def test_rank_ties_are_deterministic():
    assert metrics.rank([0.5, 0.5, 0.9]) == [2, 0, 1]


def test_calibration_perfect_and_bad():
    y = [0, 0, 1, 1]
    assert metrics.expected_calibration_error(y, [0.0, 0.0, 1.0, 1.0]) == 0.0
    assert metrics.expected_calibration_error(y, [1.0, 1.0, 0.0, 0.0]) == 1.0
    assert metrics.brier(y, [0.0, 0.0, 1.0, 1.0]) == 0.0


def test_metric_input_errors():
    with pytest.raises(ValueError):
        metrics.precision_at_k([1], [0.5, 0.2], 1)
    with pytest.raises(ValueError):
        metrics.precision_at_k([1], [0.5], 0)
    with pytest.raises(ValueError):
        metrics.expected_calibration_error([1], [1.5])
    with pytest.raises(ValueError):
        metrics.average_precision([], [])
    assert metrics.average_precision([0, 0], [0.1, 0.2]) == 0.0


def test_accuracy_trap_on_rare_events():
    y = [0] * 990 + [1] * 10
    s = [0.0] * 1000
    p = metrics.at_threshold(y, s, 0.5)
    assert p["accuracy"] == 0.99 and p["recall"] == 0.0


def test_fit_is_deterministic_and_learns_signal():
    ds = data.generate(14, 150, seed=5)
    tr, te = split.temporal_split(ds, 10)
    m1 = model.fit(tr.matrix(), tr.labels)
    m2 = model.fit(tr.matrix(), tr.labels)
    assert m1.artifact_id() == m2.artifact_id()
    s = m1.scores(te.matrix())
    assert all(0 < v < 1 for v in s)
    base = te.base_rate()
    assert metrics.average_precision(te.labels, s) > base * 2
    assert m1.meta["iterations"] < 30


def test_fit_rejects_single_class_and_bad_shapes():
    with pytest.raises(ValueError):
        model.fit([[0.0], [1.0]], [0, 0])
    with pytest.raises(ValueError):
        model.fit([], [])
    with pytest.raises(ValueError):
        model.fit([[0.0]], [0, 1])


def test_budget_threshold_and_workload():
    s = [0.9, 0.1, 0.8, 0.4]
    assert budget.threshold_for_budget(s, 1, 2) == 0.8
    assert budget.threshold_for_budget(s, 10, 10) == 0.1  # capped at len
    assert budget.workload_hours(30, 3, 12) == 2.0
    with pytest.raises(ValueError):
        budget.threshold_for_budget(s, 0, 1)
    with pytest.raises(ValueError):
        budget.threshold_for_budget([], 1, 1)
    with pytest.raises(ValueError):
        budget.workload_hours(1, 0, 5)


def test_budget_table_precision_falls_as_budget_grows():
    ds = data.generate(20, 150, seed=7)
    tr, te = split.temporal_split(ds, 14)
    m = model.fit(tr.matrix(), tr.labels)
    s = m.scores(te.matrix())
    table = budget.budget_table(te.labels, s, 6, [2, 10, 40], 12.0)
    recalls = [r["recall"] for r in table]
    assert recalls == sorted(recalls)
    assert table[0]["analyst_hours_per_day"] < table[-1]["analyst_hours_per_day"]
