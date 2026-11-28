"""Command-line entry point: ``detassure``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from detassure import __version__, experiment, gate, plugins, report


def _write(out: Path, name: str, payload) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, sort_keys=True)
    path.write_text(text + ("" if text.endswith("\n") else "\n"), encoding="utf-8")
    return path


def _effective_policy() -> dict:
    core = plugins.load_core()
    return core.policy() if core else gate.DEFAULT_POLICY


def cmd_demo(args) -> int:
    cfg = experiment.Config(seed=args.seed, daily_budget=args.budget)
    b = experiment.run_alert_budget(cfg)
    p = experiment.run_poison_gate(cfg)
    out = Path(args.out)
    _write(out, "alert_budget.json", b)
    _write(out, "poison_gate.json", p)
    _write(out, "decision_record.md", report.decision_record(b, p))
    h = b["holdout"]
    print(f"detassure {__version__} demo  (seed {cfg.seed}, {plugins.core_status()['core']})")
    print(f"[8.19] temporal holdout: {b['split']['train_events']} train / "
          f"{b['split']['test_events']} test, base rate {b['split']['test_base_rate']:.2%}")
    print(f"[8.19] accuracy {b['accuracy_trap']:.3f} (misleading)  PR-AUC {b['pr_auc']:.3f}  "
          f"ECE {b['ece']:.4f}")
    print("[8.19] budget/day  precision@k  recall  analyst-h/day")
    for r in b["budget_table"]:
        print(f"       {r['daily_budget']:>10}  {r['precision_at_k']:>11.3f}  "
              f"{r['recall']:>6.3f}  {r['analyst_hours_per_day']:>13}")
    d = b["drift"]
    print(f"[8.19] benign drift on {d['simulated']['feature']}: alerts/day "
          f"{d['alerts_per_day_before']} -> {d['alerts_per_day_after']}, precision "
          f"{d['precision_before']:.3f} -> {d['precision_after']:.3f} => {d['monitoring']['action']}")
    m = p["poison_manifest"]
    print(f"[5.15] poisoned copy: {m['flipped_count']} labels flipped ({m['direction']}), "
          f"label rate {m['label_rate_clean']} -> {m['label_rate_poisoned']}")
    for name, o in p["outcomes"].items():
        failed = ", ".join(o["gate"]["failed_checks"]) or "none"
        print(f"[5.15] gate {name:<17} {o['gate']['decision']:<8} failed: {failed}")
    if p["incident_note"]:
        print(f"[5.15] rollback target: {p['incident_note']['rollback_target']}")
    print(f"evidence written to {out}/ (alert_budget.json, poison_gate.json, decision_record.md)")
    return 0


def cmd_budget(args) -> int:
    b = experiment.run_alert_budget(experiment.Config(seed=args.seed))
    print(json.dumps({"budget_table": b["budget_table"], "slices": b["slices"]}, indent=2))
    return 0


def cmd_poison(args) -> int:
    cfg = experiment.Config(seed=args.seed, poison_fraction=args.fraction,
                            poison_direction=args.direction)
    p = experiment.run_poison_gate(cfg)
    print(json.dumps({k: p[k] for k in ("poison_manifest", "incident_note")} | {
        "decisions": {k: v["gate"]["decision"] for k, v in p["outcomes"].items()}}, indent=2))
    return 0 if p["outcomes"]["poisoned_retrain"]["gate"]["decision"] == "BLOCK" else 3


def cmd_gate(args) -> int:
    try:
        meas = json.loads(Path(args.measurements).read_text(encoding="utf-8"))
        policy = (json.loads(Path(args.policy).read_text(encoding="utf-8"))
                  if args.policy else _effective_policy())
        result = gate.evaluate(meas, policy)
    except (OSError, json.JSONDecodeError, gate.PolicyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["decision"] == "PROMOTE" else 1


def cmd_info(args) -> int:
    pol = _effective_policy()
    print(json.dumps({"version": __version__, **plugins.core_status(),
                      "policy": f"{pol['name']}@{pol['version']}",
                      "checks": len(pol["checks"])}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="detassure",
                                 description="Offline detector assurance lab (Labs 5.15, 8.19)")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run both labs and write evidence")
    d.add_argument("--out", default="runs/demo")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--budget", type=int, default=10, help="daily alert budget")
    d.set_defaults(func=cmd_demo)
    b = sub.add_parser("budget", help="precision@k / alert-budget table and slices")
    b.add_argument("--seed", type=int, default=7)
    b.set_defaults(func=cmd_budget)
    p = sub.add_parser("poison", help="poisoned-retrain promotion gate (exit 3 if not blocked)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--fraction", type=float, default=0.30)
    p.add_argument("--direction", default="pos_to_neg",
                   choices=["both", "pos_to_neg", "neg_to_pos"])
    p.set_defaults(func=cmd_poison)
    g = sub.add_parser("gate", help="evaluate a measurements JSON against a policy")
    g.add_argument("--measurements", required=True)
    g.add_argument("--policy")
    g.set_defaults(func=cmd_gate)
    i = sub.add_parser("info", help="show version, core status and policy")
    i.set_defaults(func=cmd_info)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
