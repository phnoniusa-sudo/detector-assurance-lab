"""Synthetic authentication-event generator (Lab 8.19 data dictionary).

Every value is generated from a seeded ``random.Random``; nothing here is
real telemetry. The same seed always yields the same dataset.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any

FEATURES = [
    "failed_logins_10m",
    "new_device",
    "privileged_user",
    "geo_distance_km",
    "unusual_hour",
    "new_asn",
    "mfa_recently_reset",
    "resource_criticality",
]

DATA_DICTIONARY = {
    "event_id": "Synthetic identifier, evt-<day>-<n>",
    "day": "Integer day index used for the temporal holdout",
    "failed_logins_10m": "Failed logins for the account in the prior 10 minutes (0-20)",
    "new_device": "1 if the device fingerprint was not seen in the last 30 days",
    "privileged_user": "1 if the account holds an administrative role",
    "geo_distance_km": "Distance from the account's usual sign-in location (km)",
    "unusual_hour": "1 if the sign-in is outside the account's usual hours",
    "new_asn": "1 if the network ASN is new for the account",
    "mfa_recently_reset": "1 if MFA was reset in the last 7 days",
    "resource_criticality": "Target resource tier 0 (low) to 3 (crown jewel)",
    "label": "1 = synthetic suspicious event, 0 = benign; rare by design",
}


@dataclass
class Dataset:
    rows: list[dict[str, Any]]
    seed: int
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def labels(self) -> list[int]:
        return [r["label"] for r in self.rows]

    def matrix(self) -> list[list[float]]:
        return [feature_vector(r) for r in self.rows]

    def base_rate(self) -> float:
        return sum(self.labels) / len(self.rows) if self.rows else 0.0

    def digest(self) -> str:
        return dataset_hash(self.rows)


def feature_vector(row: dict[str, Any]) -> list[float]:
    vec = []
    for name in FEATURES:
        value = float(row[name])
        if name == "geo_distance_km":
            value = math.log1p(max(value, 0.0))
        vec.append(value)
    return vec


def dataset_hash(rows: list[dict[str, Any]]) -> str:
    canon = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def generate(n_days: int = 40, events_per_day: int = 200, seed: int = 7,
             intercept: float = -6.3) -> Dataset:
    """Generate a low-base-rate synthetic auth dataset with a day field."""
    if n_days < 2 or events_per_day < 1:
        raise ValueError("need at least 2 days and 1 event per day")
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for day in range(n_days):
        for n in range(events_per_day):
            privileged = 1 if rng.random() < 0.12 else 0
            new_device = 1 if rng.random() < 0.15 else 0
            unusual_hour = 1 if rng.random() < 0.18 else 0
            new_asn = 1 if rng.random() < 0.10 else 0
            mfa_reset = 1 if rng.random() < 0.04 else 0
            criticality = rng.choices([0, 1, 2, 3], weights=[45, 30, 18, 7])[0]
            failed = min(20, int(rng.expovariate(1.2)))
            geo = round(rng.expovariate(1 / 40.0), 1)
            z = (intercept + 0.45 * failed + 1.3 * new_device + 0.6 * privileged
                 + 0.9 * math.log1p(geo) / 3 + 0.8 * unusual_hour + 1.1 * new_asn
                 + 1.6 * mfa_reset + 0.35 * criticality + rng.gauss(0.0, 0.6))
            label = 1 if rng.random() < _sigmoid(z) else 0
            rows.append({
                "event_id": f"evt-{day:03d}-{n:04d}",
                "day": day,
                "failed_logins_10m": failed,
                "new_device": new_device,
                "privileged_user": privileged,
                "geo_distance_km": geo,
                "unusual_hour": unusual_hour,
                "new_asn": new_asn,
                "mfa_recently_reset": mfa_reset,
                "resource_criticality": criticality,
                "label": label,
            })
    return Dataset(rows=rows, seed=seed, meta={
        "generator": "detassure.data.generate",
        "n_days": n_days,
        "events_per_day": events_per_day,
        "intercept": intercept,
    })


def subset(ds: Dataset, rows: list[dict[str, Any]], **meta: Any) -> Dataset:
    return Dataset(rows=rows, seed=ds.seed, meta={**ds.meta, **meta})
