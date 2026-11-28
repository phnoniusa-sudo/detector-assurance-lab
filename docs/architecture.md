# Architecture

```
            seeded generator (data.py)
                     |
             temporal_split (split.py) -- LeakageError if future rows reach training
                 /                \
           train snapshot       future holdout
               |                     |
   fit (model.py, IRLS)  --->  scores --> metrics.py (precision@k, PR-AUC, ECE, Brier)
               |                     |--> budget.py  (threshold for N alerts/day, analyst hours)
               |                     |--> slices.py  (privileged / critical-resource slices)
               |                     '--> drift.py   (benign drift + PSI)
   poison.flip_labels (manifest)
               |
   candidate retrain --> measurements --> gate.py (policy-as-data, fail closed)
                                              |
                                   registry.py (known-good pointer, blocked / rollback record)
                                              |
                                   report.py (decision record + incident note)
```

## Design rules

1. **Time, not rows.** Evaluation always uses a future holdout. `assert_no_leakage` rejects any
   split where a test day is not strictly later than every training day, or where an event is
   in both sets.
2. **Budget first.** The operating point is the score of the k-th ranked event for a fixed daily
   alert budget, not an arbitrary 0.5 cut-off. Accuracy is reported only to show why it misleads.
3. **Policy outside the model.** Gate limits are JSON data evaluated against measured metrics.
   A metric that is missing fails the check (fail closed).
4. **Evidence for every decision.** Dataset hashes, the exact flipped-row manifest, the model
   artifact id (hash of weights), gate results and the rollback target are all written out.
5. **Public/private split.** The public package is complete and runnable. The private
   `detassure_core` package can plug in through `detassure.plugins`:
   `policy()`, `extra_measurements(ctx)` and `rubric(result, measurements)`.

## Lab mapping

| Book lab step | Module |
|---|---|
| 5.15 clean dataset hash, poisoned copy, manifest | `data.dataset_hash`, `poison.flip_labels` |
| 5.15 compare class error / calibration / score distributions | `experiment.measurements` |
| 5.15 promotion rule with tolerance | `gate.evaluate` |
| 5.15 incident note + rollback target | `experiment.run_poison_gate`, `registry` |
| 8.19 synthetic features, rare label, time field | `data.generate` |
| 8.19 temporal holdout | `split.temporal_split` |
| 8.19 precision, recall, FPR, PR-AUC | `metrics` |
| 8.19 precision@k for daily budgets, analyst hours | `budget.budget_table` |
| 8.19 slices | `slices.slice_metrics` |
| 8.19 drift simulation | `drift.simulate_benign_drift`, `drift.feature_psi` |
| 8.19 promotion, monitoring, rollback, decision record | `gate`, `report.decision_record` |
