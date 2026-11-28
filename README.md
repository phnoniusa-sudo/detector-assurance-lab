# detector-assurance-lab

[![CI](https://github.com/phnoniusa-sudo/detector-assurance-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/phnoniusa-sudo/detector-assurance-lab/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue) ![deps](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen) ![license](https://img.shields.io/badge/license-MIT-green)

Offline, deterministic assurance checks for AI security detectors: **alert-budget thresholds,
temporal holdout, precision@k, calibration, slice analysis, drift monitoring and a
poisoned-model promotion gate** with evidence and a rollback record.

It turns two defensive laboratories from the book
**_AI and Cybersecurity: Strategies for Resilience and Defense_ (G. Phnoni)** into runnable code:

| Book lab | What this repo implements |
|---|---|
| **5.15** Poisoning and Drift Detection with Synthetic Data | Clean dataset hash, controlled label-flip copy with an exact manifest, clean vs poisoned retrain, calibration and score-distribution deltas, promotion gate, incident note and rollback target |
| **8.19** Build an Alert-Budget-Aware Detector | Synthetic auth events with a rare label and a time field, temporal holdout, interpretable logistic regression, precision / recall / FPR / PR-AUC, precision@k per daily alert budget, analyst-hour estimate, privileged and critical-resource slices, benign drift simulation, monitoring and rollback triggers, decision record |

Related chapters: 5 (data poisoning and model integrity) and 8 (ML for detection: base rates,
alert budgets, the "99.9% accurate detector" case).

> Sensitive components (tuned gate thresholds, segment floors, targeted poisoning scenario
> library, detection-tuning data and the assurance scoring rubric) are kept in a private
> repository and are available on request. This public repository runs completely without them.

## Why

A detector that is 94% "accurate" on a 3% base rate can still waste analyst time, and a retrain
on poisoned labels can keep the same ranking metrics while quietly changing calibration. This lab
makes those failure modes measurable and puts a gate, evidence and a rollback target in front of
every promotion.

## Quickstart

```bash
python -m pip install -e ".[dev]"   # no runtime dependencies
pytest -q
detassure demo --out runs/demo      # both labs, writes JSON evidence + decision_record.md
detassure poison --fraction 0.3     # exit 0 when the poisoned candidate is BLOCKED
detassure gate --measurements examples/measurements.json
detassure info                      # shows whether the private core is installed
```

Without installing: `PYTHONPATH=src python -m detassure demo`.

## Demo output

```
detassure 0.1.0 demo  (seed 7, not installed (public defaults in use))
[8.19] temporal holdout: 6000 train / 2000 test, base rate 2.90%
[8.19] accuracy 0.940 (misleading)  PR-AUC 0.133  ECE 0.0052
[8.19] budget/day  precision@k  recall  analyst-h/day
                5        0.240   0.207            1.0
               10        0.190   0.328            2.0
               25        0.120   0.517            5.0
               50        0.072   0.621           10.0
[8.19] benign drift on geo_distance_km: alerts/day 10.0 -> 14.6, precision 0.190 -> 0.130 => INVESTIGATE_DRIFT
[5.15] poisoned copy: 47 labels flipped (pos_to_neg), label rate 0.026 -> 0.01817
[5.15] gate clean_retrain     PROMOTE  failed: none
[5.15] gate poisoned_retrain  BLOCK    failed: calibration-regression, label-rate-shift
[5.15] rollback target: model-a9dbfb0260d2
evidence written to runs/demo/ (alert_budget.json, poison_gate.json, decision_record.md)
```

What it shows: a temporal holdout instead of a random split; why accuracy (0.94) is the wrong
number; how precision falls and analyst hours rise as the daily budget grows; a benign travel-season
drift pushing alert volume up 46% and triggering a drift investigation; and a poisoned retrain
(30% of malicious training labels flipped to benign) that **keeps nearly the same precision@k**
yet is blocked by the calibration and label-rate checks, with the known-good model named as the
rollback target.

## Gate policy

Policies are JSON data evaluated outside the model. Each check is
`{"id", "metric", "op", "limit", "why"}`; a missing metric fails closed. The public defaults in
`detassure/gate.py` are **illustrative, not tuned**. When the private `detassure_core` package is
installed, `detassure.plugins` loads its policy, extra segment measurements and scoring rubric
automatically (`DETASSURE_NO_CORE=1` forces the public defaults).

## Layout

```
src/detassure/
  data.py        seeded synthetic auth events + data dictionary + dataset hash
  split.py       temporal holdout and leakage checks
  model.py       pure-Python logistic regression (IRLS, ridge), artifact id
  metrics.py     confusion, precision@k, PR-AUC, PR curve, ECE, Brier
  budget.py      threshold for a daily alert budget, analyst workload
  slices.py      privileged / critical-resource slice metrics
  drift.py       benign drift simulation, PSI
  poison.py      controlled label flips with manifest (measurement only)
  gate.py        policy-as-data promotion gate, monitoring triggers
  registry.py    known-good pointer, blocked-promotion and rollback records
  report.py      decision record and incident note
  experiment.py  Lab 8.19 and Lab 5.15 runners
  cli.py         `detassure` command
docs/architecture.md   design rules and lab-step mapping
```

## Limits

- Synthetic data and a toy logistic-regression detector; the numbers illustrate the method, not
  any production system.
- Default thresholds are illustrative. Segment-targeted or slow multi-round poisoning can stay
  inside aggregate tolerances; detecting it needs the segment floors kept in the private core.
- Stdlib only, single process, in memory. No model serving, no streaming, no real telemetry.
- Not a substitute for a reviewed model-risk process or human sign-off on promotions.

## License

MIT, Copyright (c) 2026 Golamreza Phnoni / Phnoni LLC. See [LICENSE](LICENSE) and
[SECURITY.md](SECURITY.md).
