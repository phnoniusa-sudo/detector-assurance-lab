"""End-to-end runs for Lab 8.19 (alert budget) and Lab 5.15 (poisoned-model gate)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from detassure import budget, data, drift, gate, metrics, model, plugins, poison, slices, split
from detassure.registry import Registry


@dataclass
class Config:
    n_days: int = 40
    events_per_day: int = 200
    train_days: int = 30
    seed: int = 7
    daily_budget: int = 10
    budgets: tuple[int, ...] = (5, 10, 25, 50)
    minutes_per_alert: float = 12.0
    poison_fraction: float = 0.30
    poison_direction: str = "pos_to_neg"


def _evaluate_model(m: model.LogisticModel, test: data.Dataset, days: int,
                    daily_budget: int) -> dict[str, Any]:
    y = test.labels
    s = m.scores(test.matrix())
    thr = budget.threshold_for_budget(s, daily_budget, days)
    point = metrics.at_threshold(y, s, thr)
    means = metrics.class_means(y, s)
    return {
        "scores": s,
        "threshold": thr,
        "point": point,
        "precision_at_budget": metrics.precision_at_k(y, s, daily_budget * days),
        "recall_at_budget": point["recall"],
        "pr_auc": metrics.average_precision(y, s),
        "ece": metrics.expected_calibration_error(y, s),
        "brier": metrics.brier(y, s),
        "pos_score_mean": means["pos"],
        "neg_score_mean": means["neg"],
    }


def run_alert_budget(cfg: Config | None = None) -> dict[str, Any]:
    """Lab 8.19: temporal holdout, precision@k budget table, slices, drift, gate."""
    cfg = cfg or Config()
    ds = data.generate(cfg.n_days, cfg.events_per_day, cfg.seed)
    train, test = split.temporal_split(ds, cfg.train_days)
    test_days = cfg.n_days - cfg.train_days
    m = model.fit(train.matrix(), train.labels)
    ev = _evaluate_model(m, test, test_days, cfg.daily_budget)
    y, s = test.labels, ev["scores"]

    drifted = drift.simulate_benign_drift(test)
    s_drift = m.scores(drifted.matrix())
    drift_point = metrics.at_threshold(drifted.labels, s_drift, ev["threshold"])
    fpsi = drift.feature_psi(train, drifted)
    core = plugins.load_core()
    policy = core.policy() if core else gate.DEFAULT_POLICY
    mon = gate.monitoring_triggers(fpsi, ev["point"]["alerts"] / test_days,
                                   drift_point["alerts"] / test_days, policy)
    return {
        "lab": "8.19 alert-budget-aware detector",
        "data_dictionary": data.DATA_DICTIONARY,
        "split": split.describe_split(train, test),
        "model": {"artifact": m.artifact_id(), "weights": dict(
            (k, round(v, 4)) for k, v in m.explain())},
        "holdout": {k: round(ev["point"][k], 4) if isinstance(ev["point"][k], float)
                    else ev["point"][k] for k in ev["point"]},
        "pr_auc": round(ev["pr_auc"], 4),
        "ece": round(ev["ece"], 4),
        "accuracy_trap": round(ev["point"]["accuracy"], 4),
        "pr_curve": metrics.pr_curve(y, s, points=8),
        "budget_table": budget.budget_table(y, s, test_days, cfg.budgets, cfg.minutes_per_alert),
        "slices": slices.slice_metrics(test.rows, s, ev["threshold"]),
        "drift": {"simulated": drifted.meta["drift"],
                  "alerts_per_day_before": round(ev["point"]["alerts"] / test_days, 2),
                  "alerts_per_day_after": round(drift_point["alerts"] / test_days, 2),
                  "precision_before": round(ev["point"]["precision"], 4),
                  "precision_after": round(drift_point["precision"], 4),
                  "feature_psi": fpsi, "monitoring": mon},
        "core": plugins.core_status(),
    }


def run_poison_gate(cfg: Config | None = None) -> dict[str, Any]:
    """Lab 5.15: clean vs poisoned retrain, promotion gate, rollback record."""
    cfg = cfg or Config()
    ds = data.generate(cfg.n_days, cfg.events_per_day, cfg.seed)
    train, test = split.temporal_split(ds, cfg.train_days)
    test_days = cfg.n_days - cfg.train_days
    core = plugins.load_core()
    policy = core.policy() if core else gate.DEFAULT_POLICY

    registry = Registry()
    baseline = model.fit(train.matrix(), train.labels)
    base_ev = _evaluate_model(baseline, test, test_days, cfg.daily_budget)
    registry.register(baseline.artifact_id(), dataset=train.digest(), role="baseline")
    registry.known_good = baseline.artifact_id()

    poisoned_train, manifest = poison.flip_labels(train, cfg.poison_fraction, cfg.seed,
                                                  cfg.poison_direction)
    outcomes = {}
    for name, tr in (("clean_retrain", train), ("poisoned_retrain", poisoned_train)):
        cand = model.fit(tr.matrix(), tr.labels)
        ev = _evaluate_model(cand, test, test_days, cfg.daily_budget)
        meas = measurements(base_ev, ev, train, tr)
        if core and hasattr(core, "extra_measurements"):
            meas.update(core.extra_measurements({
                "test": test, "baseline_scores": base_ev["scores"],
                "candidate_scores": ev["scores"], "baseline_threshold": base_ev["threshold"],
                "candidate_threshold": ev["threshold"], "train": train, "candidate_train": tr}))
        result = gate.evaluate(meas, policy)
        art = cand.artifact_id()
        if art not in registry.artifacts:
            registry.register(art, dataset=tr.digest(), role=name)
        rec = registry.promote(art, result)
        if core and hasattr(core, "rubric"):
            result["rubric"] = core.rubric(result, meas)
        outcomes[name] = {"artifact": art, "gate": result, "registry_event": rec,
                          "measurements": {k: round(v, 5) for k, v in meas.items()}}
    poisoned = outcomes["poisoned_retrain"]
    incident = None
    if poisoned["gate"]["decision"] == "BLOCK":
        incident = {
            "affected_artifact": poisoned["artifact"],
            "evidence": {"manifest": manifest, "failed_checks": poisoned["gate"]["failed_checks"]},
            "containment": "Candidate not promoted; training snapshot quarantined for "
                           "label-provenance review",
            "rollback_target": registry.known_good,
        }
    return {
        "lab": "5.15 poisoning and drift detection",
        "policy": policy.get("name"),
        "baseline_artifact": baseline.artifact_id(),
        "poison_manifest": manifest,
        "outcomes": outcomes,
        "incident_note": incident,
        "registry_history": registry.history,
        "core": plugins.core_status(),
    }


def measurements(base_ev: dict, cand_ev: dict, base_train: data.Dataset,
                 cand_train: data.Dataset) -> dict[str, float]:
    return {
        "candidate.precision_at_budget": cand_ev["precision_at_budget"],
        "candidate.recall_at_budget": cand_ev["recall_at_budget"],
        "candidate.pr_auc": cand_ev["pr_auc"],
        "candidate.ece": cand_ev["ece"],
        "delta.recall_at_budget": cand_ev["recall_at_budget"] - base_ev["recall_at_budget"],
        "delta.pr_auc": cand_ev["pr_auc"] - base_ev["pr_auc"],
        "delta.pos_score_mean": cand_ev["pos_score_mean"] - base_ev["pos_score_mean"],
        "delta.ece": cand_ev["ece"] - base_ev["ece"],
        "delta.train_label_rate": cand_train.base_rate() - base_train.base_rate(),
    }
