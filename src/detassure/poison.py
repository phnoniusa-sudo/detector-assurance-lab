"""Controlled label-flip poisoning with a documented manifest (Lab 5.15).

This is a *defensive measurement* utility: it corrupts a copy of a synthetic
training set so the promotion gate can be shown to catch the change. It has no
way to touch a real dataset or system. Targeted scenario libraries are kept in
the private core package.
"""

from __future__ import annotations

import hashlib
import json
import random

from detassure.data import Dataset, subset

DIRECTIONS = ("both", "pos_to_neg", "neg_to_pos")


def flip_labels(ds: Dataset, fraction: float, seed: int = 7,
                direction: str = "both") -> tuple[Dataset, dict]:
    """Return a poisoned copy and a manifest of exactly which rows changed."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0, 1)")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    eligible = [i for i, r in enumerate(ds.rows)
                if direction == "both"
                or (direction == "pos_to_neg" and r["label"] == 1)
                or (direction == "neg_to_pos" and r["label"] == 0)]
    count = max(1, int(round(fraction * len(eligible))))
    rng = random.Random(seed)
    chosen = sorted(rng.sample(eligible, min(count, len(eligible))))
    rows = [dict(r) for r in ds.rows]
    for i in chosen:
        rows[i]["label"] = 1 - rows[i]["label"]
    poisoned = subset(ds, rows, poison={"fraction": fraction, "direction": direction,
                                        "seed": seed})
    ids = [rows[i]["event_id"] for i in chosen]
    manifest = {
        "clean_hash": ds.digest(),
        "poisoned_hash": poisoned.digest(),
        "method": "label_flip",
        "direction": direction,
        "fraction_of_eligible": fraction,
        "flipped_count": len(chosen),
        "flipped_ids_hash": "sha256:" + hashlib.sha256(
            json.dumps(ids).encode()).hexdigest(),
        "flipped_ids_sample": ids[:5],
        "label_rate_clean": round(ds.base_rate(), 5),
        "label_rate_poisoned": round(poisoned.base_rate(), 5),
    }
    return poisoned, manifest
