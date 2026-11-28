"""Alert-budget operating points and analyst workload (Lab 8.19 steps 5-6)."""

from __future__ import annotations

from typing import Sequence

from detassure import metrics


def threshold_for_budget(scores: Sequence[float], daily_budget: int, days: int) -> float:
    """Score of the k-th ranked event, where k = daily_budget * days."""
    if daily_budget <= 0 or days <= 0:
        raise ValueError("daily_budget and days must be positive")
    if not scores:
        raise ValueError("no scores to rank")
    order = metrics.rank(scores)
    k = min(daily_budget * days, len(order))
    return scores[order[k - 1]]


def budget_table(y: Sequence[int], s: Sequence[float], days: int,
                 budgets: Sequence[int], minutes_per_alert: float) -> list[dict]:
    rows = []
    for b in budgets:
        k = b * days
        thr = threshold_for_budget(s, b, days)
        point = metrics.at_threshold(y, s, thr)
        rows.append({
            "daily_budget": b,
            "k": k,
            "precision_at_k": round(metrics.precision_at_k(y, s, k), 4),
            "threshold": round(thr, 6),
            "recall": round(point["recall"], 4),
            "alerts_per_day": round(point["alerts"] / days, 2),
            "analyst_hours_per_day": round(point["alerts"] / days * minutes_per_alert / 60, 2),
        })
    return rows


def workload_hours(alerts: int, days: int, minutes_per_alert: float) -> float:
    if days <= 0 or minutes_per_alert < 0:
        raise ValueError("days must be positive and minutes non-negative")
    return alerts / days * minutes_per_alert / 60
