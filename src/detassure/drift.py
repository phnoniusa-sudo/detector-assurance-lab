"""Benign data drift simulation and Population Stability Index (Lab 8.19 step 8)."""

from __future__ import annotations

import math
import random
from typing import Sequence

from detassure.data import FEATURES, Dataset, subset


def psi(expected: Sequence[float], actual: Sequence[float], bins: int = 10) -> float:
    """Population Stability Index using quantile bins of the expected sample."""
    if not expected or not actual:
        raise ValueError("both samples must be non-empty")
    ordered = sorted(expected)
    edges = sorted({ordered[min(len(ordered) - 1, int(len(ordered) * q / bins))]
                    for q in range(1, bins)})

    def hist(xs: Sequence[float]) -> list[float]:
        counts = [0] * (len(edges) + 1)
        for v in xs:
            j = 0
            while j < len(edges) and v > edges[j]:
                j += 1
            counts[j] += 1
        return [max(c / len(xs), 1e-4) for c in counts]

    e, a = hist(expected), hist(actual)
    return sum((ai - ei) * math.log(ai / ei) for ei, ai in zip(e, a))


def feature_psi(reference: Dataset, current: Dataset) -> dict[str, float]:
    ref = reference.matrix()
    cur = current.matrix()
    return {name: round(psi([r[j] for r in ref], [c[j] for c in cur]), 4)
            for j, name in enumerate(FEATURES)}


def simulate_benign_drift(ds: Dataset, feature: str = "geo_distance_km",
                          factor: float = 4.0, fraction: float = 0.5,
                          seed: int = 11) -> Dataset:
    """Shift one benign feature for a fraction of benign rows (e.g. a travel season).

    Labels never change; this models a legitimate behaviour change that a
    detector must tolerate, not an attack.
    """
    if feature not in FEATURES:
        raise ValueError(f"unknown feature {feature!r}")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    rng = random.Random(seed)
    rows = []
    for r in ds.rows:
        row = dict(r)
        if row["label"] == 0 and rng.random() < fraction:
            if feature == "geo_distance_km":
                row[feature] = round(row[feature] * factor + 50.0, 1)
            elif isinstance(row[feature], int) and feature != "resource_criticality":
                row[feature] = 1 if row[feature] == 0 or factor >= 1 else 0
            else:
                row[feature] = min(3, int(row[feature] + factor))
        rows.append(row)
    return subset(ds, rows, drift={"feature": feature, "factor": factor, "fraction": fraction})

