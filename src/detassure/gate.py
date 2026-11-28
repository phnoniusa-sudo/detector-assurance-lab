"""Policy-as-data promotion gate.

A policy is a list of checks ``{"id", "metric", "op", "limit", "why"}``. The
gate never reads model output text; it only compares measured metrics with
limits that live outside the model. The public package ships *illustrative*
defaults. Tuned limits, segment floors and the assurance rubric are kept in
the private ``detassure_core`` package and are loaded automatically when
installed (see ``detassure.plugins``).
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any

OPS = {"<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt}

# Illustrative defaults: deliberately simple and NOT tuned for any environment.
DEFAULT_POLICY: dict[str, Any] = {
    "name": "public-default",
    "version": "0.1",
    "checks": [
        {"id": "budget-precision", "metric": "candidate.precision_at_budget", "op": ">=",
         "limit": 0.08, "why": "Alerts at the chosen budget must be worth an analyst's time"},
        {"id": "budget-recall", "metric": "candidate.recall_at_budget", "op": ">=",
         "limit": 0.15, "why": "The operating point must still catch a useful share of attacks"},
        {"id": "calibration", "metric": "candidate.ece", "op": "<=", "limit": 0.05,
         "why": "Scores are used as probabilities by downstream triage"},
        {"id": "recall-regression", "metric": "delta.recall_at_budget", "op": ">=",
         "limit": -0.10, "why": "A retrain must not silently lose detections"},
        {"id": "calibration-regression", "metric": "delta.ece", "op": "<=", "limit": 0.005,
         "why": "A calibration jump after retrain often means the labels changed"},
        {"id": "pos-score-shift", "metric": "delta.pos_score_mean", "op": ">=",
         "limit": -0.05, "why": "Scores on known-bad events falling is a poisoning signal"},
        {"id": "label-rate-shift", "metric": "delta.train_label_rate", "op": ">=",
         "limit": -0.003, "why": "Training labels drifting toward benign needs provenance review"},
    ],
    "monitoring": {"max_feature_psi": 0.25, "max_alert_volume_ratio": 1.5},
}


class PolicyError(ValueError):
    """Raised when a gate policy is malformed."""


@dataclass
class CheckResult:
    id: str
    metric: str
    op: str
    limit: float
    value: float | None
    passed: bool
    why: str

    def to_dict(self) -> dict:
        return {"id": self.id, "metric": self.metric, "op": self.op, "limit": self.limit,
                "value": None if self.value is None else round(self.value, 5),
                "passed": self.passed, "why": self.why}


def validate_policy(policy: dict[str, Any]) -> None:
    checks = policy.get("checks")
    if not isinstance(checks, list) or not checks:
        raise PolicyError("policy needs a non-empty 'checks' list")
    seen = set()
    for c in checks:
        for key in ("id", "metric", "op", "limit"):
            if key not in c:
                raise PolicyError(f"check {c.get('id', '?')} missing {key!r}")
        if c["op"] not in OPS:
            raise PolicyError(f"check {c['id']}: unsupported op {c['op']!r}")
        if not isinstance(c["limit"], (int, float)) or isinstance(c["limit"], bool):
            raise PolicyError(f"check {c['id']}: limit must be numeric")
        if c["id"] in seen:
            raise PolicyError(f"duplicate check id {c['id']!r}")
        seen.add(c["id"])


def evaluate(measurements: dict[str, float], policy: dict[str, Any] | None = None) -> dict:
    """Evaluate every check. A missing metric FAILS closed."""
    policy = policy or DEFAULT_POLICY
    validate_policy(policy)
    results = []
    for c in policy["checks"]:
        value = measurements.get(c["metric"])
        passed = value is not None and OPS[c["op"]](value, c["limit"])
        results.append(CheckResult(c["id"], c["metric"], c["op"], c["limit"], value,
                                   passed, c.get("why", "")))
    failed = [r.id for r in results if not r.passed]
    return {
        "policy": f"{policy.get('name', 'unnamed')}@{policy.get('version', '?')}",
        "decision": "PROMOTE" if not failed else "BLOCK",
        "failed_checks": failed,
        "checks": [r.to_dict() for r in results],
    }


def monitoring_triggers(feature_psi: dict[str, float], baseline_alerts_per_day: float,
                        current_alerts_per_day: float,
                        policy: dict[str, Any] | None = None) -> dict:
    mon = (policy or DEFAULT_POLICY).get("monitoring", DEFAULT_POLICY["monitoring"])
    drifted = {k: v for k, v in feature_psi.items() if v > mon["max_feature_psi"]}
    ratio = (current_alerts_per_day / baseline_alerts_per_day
             if baseline_alerts_per_day else float("inf"))
    rollback = ratio > mon["max_alert_volume_ratio"]
    return {
        "drifted_features": drifted,
        "alert_volume_ratio": round(ratio, 3),
        "rollback_trigger": rollback,
        "action": ("ROLLBACK_OR_RETUNE: alert volume exceeds budget tolerance" if rollback
                   else "INVESTIGATE_DRIFT" if drifted else "OK"),
    }
