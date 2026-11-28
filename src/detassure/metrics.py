"""Rare-event detector metrics: confusion, precision@k, PR-AUC, calibration."""

from __future__ import annotations

from typing import Sequence


def _check(y: Sequence[int], s: Sequence[float]) -> None:
    if len(y) != len(s):
        raise ValueError("labels and scores must be the same length")
    if not y:
        raise ValueError("need at least one example")


def rank(scores: Sequence[float]) -> list[int]:
    """Indices sorted by descending score; ties broken by index (deterministic)."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def confusion(y: Sequence[int], pred: Sequence[int]) -> dict[str, int]:
    _check(y, pred)
    tp = sum(1 for a, b in zip(y, pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y, pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y, pred) if a == 1 and b == 0)
    tn = len(y) - tp - fp - fn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def rates(cm: dict[str, int]) -> dict[str, float]:
    tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
    }


def at_threshold(y: Sequence[int], s: Sequence[float], threshold: float) -> dict:
    _check(y, s)
    pred = [1 if v >= threshold else 0 for v in s]
    cm = confusion(y, pred)
    return {"threshold": threshold, "alerts": cm["tp"] + cm["fp"], **cm, **rates(cm)}


def precision_at_k(y: Sequence[int], s: Sequence[float], k: int) -> float:
    _check(y, s)
    if k <= 0:
        raise ValueError("k must be positive")
    top = rank(s)[: min(k, len(s))]
    return sum(y[i] for i in top) / len(top)


def average_precision(y: Sequence[int], s: Sequence[float]) -> float:
    """PR-AUC as average precision (step-wise, no interpolation)."""
    _check(y, s)
    positives = sum(y)
    if positives == 0:
        return 0.0
    hits = 0
    total = 0.0
    for n, i in enumerate(rank(s), start=1):
        if y[i] == 1:
            hits += 1
            total += hits / n
    return total / positives


def pr_curve(y: Sequence[int], s: Sequence[float], points: int = 10) -> list[dict]:
    _check(y, s)
    order = rank(s)
    positives = max(sum(y), 1)
    out = []
    step = max(1, len(order) // points)
    hits = 0
    for n, i in enumerate(order, start=1):
        hits += y[i]
        if n % step == 0 or n == len(order):
            out.append({"k": n, "precision": round(hits / n, 4),
                        "recall": round(hits / positives, 4), "threshold": round(s[i], 6)})
    return out


def expected_calibration_error(y: Sequence[int], s: Sequence[float], bins: int = 10) -> float:
    _check(y, s)
    buckets: list[list[int]] = [[] for _ in range(bins)]
    for i, v in enumerate(s):
        if not 0.0 <= v <= 1.0:
            raise ValueError("scores must be probabilities in [0, 1]")
        buckets[min(int(v * bins), bins - 1)].append(i)
    n = len(s)
    ece = 0.0
    for idx in buckets:
        if idx:
            conf = sum(s[i] for i in idx) / len(idx)
            acc = sum(y[i] for i in idx) / len(idx)
            ece += len(idx) / n * abs(conf - acc)
    return ece


def brier(y: Sequence[int], s: Sequence[float]) -> float:
    _check(y, s)
    return sum((v - t) ** 2 for t, v in zip(y, s)) / len(y)


def class_means(y: Sequence[int], s: Sequence[float]) -> dict[str, float]:
    _check(y, s)
    pos = [v for t, v in zip(y, s) if t == 1]
    neg = [v for t, v in zip(y, s) if t == 0]
    return {"pos": sum(pos) / len(pos) if pos else 0.0,
            "neg": sum(neg) / len(neg) if neg else 0.0}
