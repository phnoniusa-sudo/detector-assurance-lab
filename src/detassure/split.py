"""Temporal holdout (Lab 8.19 step 2): split by time, never by row order."""

from __future__ import annotations

from detassure.data import Dataset, subset


class LeakageError(ValueError):
    """Raised when a split lets future events into training."""


def temporal_split(ds: Dataset, train_days: int) -> tuple[Dataset, Dataset]:
    days = sorted({r["day"] for r in ds.rows})
    if not 0 < train_days < len(days):
        raise ValueError(f"train_days must be between 1 and {len(days) - 1}")
    cutoff = days[train_days - 1]
    train = [r for r in ds.rows if r["day"] <= cutoff]
    test = [r for r in ds.rows if r["day"] > cutoff]
    tr = subset(ds, train, split="train", cutoff_day=cutoff)
    te = subset(ds, test, split="test", cutoff_day=cutoff)
    assert_no_leakage(tr, te)
    return tr, te


def assert_no_leakage(train: Dataset, test: Dataset) -> None:
    if not train.rows or not test.rows:
        raise LeakageError("train and test must both be non-empty")
    latest_train = max(r["day"] for r in train.rows)
    earliest_test = min(r["day"] for r in test.rows)
    if earliest_test <= latest_train:
        raise LeakageError(
            f"temporal leakage: test starts on day {earliest_test} but training "
            f"includes day {latest_train}")
    overlap = {r["event_id"] for r in train.rows} & {r["event_id"] for r in test.rows}
    if overlap:
        raise LeakageError(f"{len(overlap)} events appear in both train and test")


def describe_split(train: Dataset, test: Dataset) -> dict:
    return {
        "rule": "train = days <= cutoff; test = days > cutoff (future holdout)",
        "cutoff_day": train.meta.get("cutoff_day"),
        "train_events": len(train.rows),
        "test_events": len(test.rows),
        "train_base_rate": round(train.base_rate(), 4),
        "test_base_rate": round(test.base_rate(), 4),
        "train_hash": train.digest(),
        "test_hash": test.digest(),
    }
