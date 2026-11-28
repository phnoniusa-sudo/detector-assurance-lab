import json

from detassure import cli, experiment, plugins, report


def test_core_disabled_in_public_suite():
    assert plugins.load_core() is None
    assert "not installed" in plugins.core_status()["core"]


def test_alert_budget_run(small_cfg):
    r = experiment.run_alert_budget(small_cfg)
    assert r["split"]["cutoff_day"] == small_cfg.train_days - 1
    assert len(r["budget_table"]) == 3
    assert r["accuracy_trap"] > r["holdout"]["precision"]
    assert r["drift"]["alerts_per_day_after"] >= r["drift"]["alerts_per_day_before"]
    assert set(r["slices"]) == {"privileged", "non_privileged", "critical_resource",
                                "non_critical_resource"}


def test_poison_gate_blocks_poison_and_keeps_clean():
    r = experiment.run_poison_gate()
    assert r["outcomes"]["clean_retrain"]["gate"]["decision"] == "PROMOTE"
    assert r["outcomes"]["poisoned_retrain"]["gate"]["decision"] == "BLOCK"
    assert r["incident_note"]["rollback_target"] == r["baseline_artifact"]
    assert r["poison_manifest"]["flipped_count"] > 0


def test_poison_run_is_deterministic(small_cfg):
    a = experiment.run_poison_gate(small_cfg)
    b = experiment.run_poison_gate(small_cfg)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_decision_record_mentions_key_sections(small_cfg):
    md = report.decision_record(experiment.run_alert_budget(small_cfg),
                                experiment.run_poison_gate(small_cfg))
    for heading in ("Operating point", "Alert budget", "Slices", "Drift", "Residual risk"):
        assert heading in md


def test_cli_demo_writes_evidence(tmp_path, capsys):
    assert cli.main(["demo", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "BLOCK" in out and "PROMOTE" in out
    for name in ("alert_budget.json", "poison_gate.json", "decision_record.md"):
        assert (tmp_path / name).exists()


def test_cli_gate_exit_codes(tmp_path, capsys):
    meas = tmp_path / "m.json"
    meas.write_text(json.dumps({"candidate.ece": 0.01}))
    assert cli.main(["gate", "--measurements", str(meas)]) == 1  # missing metrics fail closed
    pol = tmp_path / "p.json"
    pol.write_text(json.dumps({"name": "t", "version": "1", "checks": [
        {"id": "c", "metric": "candidate.ece", "op": "<=", "limit": 0.05}]}))
    assert cli.main(["gate", "--measurements", str(meas), "--policy", str(pol)]) == 0
    pol.write_text("{not json")
    assert cli.main(["gate", "--measurements", str(meas), "--policy", str(pol)]) == 2
    assert cli.main(["gate", "--measurements", str(tmp_path / "missing.json")]) == 2


def test_cli_poison_and_info(capsys):
    assert cli.main(["poison"]) == 0
    assert cli.main(["info"]) == 0
    assert "public-default" in capsys.readouterr().out
    assert cli.main(["poison", "--fraction", "2"]) == 2
