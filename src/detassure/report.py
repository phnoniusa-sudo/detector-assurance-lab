"""Decision record (Lab 8.19 step 10) and incident note (Lab 5.15) renderers."""

from __future__ import annotations


def decision_record(budget_run: dict, poison_run: dict) -> str:
    h = budget_run["holdout"]
    sp = budget_run["split"]
    d = budget_run["drift"]
    lines = [
        "# Detector decision record (synthetic)",
        "",
        "## Operating point",
        f"- Temporal holdout: {sp['rule']} (cutoff day {sp['cutoff_day']}; "
        f"{sp['train_events']} train / {sp['test_events']} test events, "
        f"test base rate {sp['test_base_rate']:.2%}).",
        f"- Chosen budget: {h['alerts']} alerts over the holdout at threshold {h['threshold']}.",
        f"- Precision {h['precision']:.3f}, recall {h['recall']:.3f}, FPR {h['fpr']:.4f}, "
        f"PR-AUC {budget_run['pr_auc']:.3f}, ECE {budget_run['ece']:.4f}.",
        f"- Accuracy is {budget_run['accuracy_trap']:.3f} and is NOT used for the decision: "
        "it is dominated by the benign base rate.",
        "",
        "## Alert budget",
        "| daily budget | precision@k | recall | analyst h/day |",
        "|---|---|---|---|",
    ]
    for r in budget_run["budget_table"]:
        lines.append(f"| {r['daily_budget']} | {r['precision_at_k']:.3f} | {r['recall']:.3f} | "
                     f"{r['analyst_hours_per_day']} |")
    lines += ["", "## Slices", "| slice | events | positives | precision | recall |",
              "|---|---|---|---|---|"]
    for name, m in budget_run["slices"].items():
        if m.get("events"):
            lines.append(f"| {name} | {m['events']} | {m['positives']} | {m['precision']:.3f} | "
                         f"{m['recall']:.3f} |")
    lines += [
        "", "## Drift and monitoring",
        f"- Simulated benign drift on `{d['simulated']['feature']}`: alerts/day "
        f"{d['alerts_per_day_before']} -> {d['alerts_per_day_after']}, precision "
        f"{d['precision_before']:.3f} -> {d['precision_after']:.3f}.",
        f"- Monitoring action: **{d['monitoring']['action']}** "
        f"(alert volume ratio {d['monitoring']['alert_volume_ratio']}).",
        "", "## Promotion gate (poisoned retrain)",
    ]
    for name, o in poison_run["outcomes"].items():
        lines.append(f"- {name}: **{o['gate']['decision']}** "
                     f"(failed: {', '.join(o['gate']['failed_checks']) or 'none'})")
    inc = poison_run.get("incident_note")
    if inc:
        lines += ["", "## Incident note",
                  f"- Affected artifact: `{inc['affected_artifact']}`",
                  f"- Evidence: manifest {inc['evidence']['manifest']['poisoned_hash'][:23]}..., "
                  f"{inc['evidence']['manifest']['flipped_count']} flipped labels",
                  f"- Containment: {inc['containment']}",
                  f"- Rollback target: `{inc['rollback_target']}`"]
    lines += ["", "## Residual risk",
              "- Synthetic data only; thresholds are illustrative public defaults unless the "
              "private core policy is installed.",
              "- A slow, segment-targeted poisoning campaign can stay inside aggregate "
              "tolerances; segment floors are part of the private core policy.",
              f"- Gate policy: {poison_run['policy']}; core: {poison_run['core']['core']}.", ""]
    return "\n".join(lines)
