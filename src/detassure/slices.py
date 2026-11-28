"""Slice analysis (Lab 8.19 step 7): aggregate metrics hide segment failures."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from detassure import metrics

DEFAULT_SLICES: dict[str, Callable[[dict[str, Any]], bool]] = {
    "privileged": lambda r: r["privileged_user"] == 1,
    "non_privileged": lambda r: r["privileged_user"] == 0,
    "critical_resource": lambda r: r["resource_criticality"] >= 2,
    "non_critical_resource": lambda r: r["resource_criticality"] < 2,
}


def slice_metrics(rows: Sequence[dict[str, Any]], scores: Sequence[float], threshold: float,
                  slices: dict[str, Callable[[dict[str, Any]], bool]] | None = None) -> dict:
    if len(rows) != len(scores):
        raise ValueError("rows and scores must align")
    out = {}
    for name, pred in (slices or DEFAULT_SLICES).items():
        idx = [i for i, r in enumerate(rows) if pred(r)]
        if not idx:
            out[name] = {"events": 0}
            continue
        y = [rows[i]["label"] for i in idx]
        s = [scores[i] for i in idx]
        point = metrics.at_threshold(y, s, threshold)
        out[name] = {
            "events": len(idx),
            "positives": sum(y),
            "alerts": point["alerts"],
            "precision": round(point["precision"], 4),
            "recall": round(point["recall"], 4),
        }
    return out
