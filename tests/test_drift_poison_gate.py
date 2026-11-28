import json

import pytest

from detassure import data, drift, gate, poison
from detassure.registry import Registry


def test_psi_zero_for_same_and_large_for_shift():
    xs = [float(i % 50) for i in range(500)]
    assert drift.psi(xs, xs) < 1e-9
    assert drift.psi(xs, [x + 40 for x in xs]) > 0.25
    with pytest.raises(ValueError):
        drift.psi([], xs)


def test_benign_drift_changes_feature_not_labels():
    ds = data.generate(5, 100, seed=2)
    dr = drift.simulate_benign_drift(ds)
    assert dr.labels == ds.labels
    psis = drift.feature_psi(ds, dr)
    assert psis["geo_distance_km"] > 0.25
    assert psis["privileged_user"] < 0.01
    with pytest.raises(ValueError):
        drift.simulate_benign_drift(ds, feature="nope")
    with pytest.raises(ValueError):
        drift.simulate_benign_drift(ds, fraction=0)


def test_flip_manifest_is_exact_and_reproducible():
    ds = data.generate(10, 100, seed=7)
    p1, m1 = poison.flip_labels(ds, 0.3, seed=1, direction="pos_to_neg")
    p2, m2 = poison.flip_labels(ds, 0.3, seed=1, direction="pos_to_neg")
    assert m1 == m2
    changed = sum(1 for a, b in zip(ds.rows, p1.rows) if a["label"] != b["label"])
    assert changed == m1["flipped_count"]
    assert m1["clean_hash"] == ds.digest() != m1["poisoned_hash"]
    assert p1.base_rate() < ds.base_rate()
    assert ds.digest() == data.generate(10, 100, seed=7).digest()  # original untouched


def test_flip_rejects_bad_args():
    ds = data.generate(3, 20)
    with pytest.raises(ValueError):
        poison.flip_labels(ds, 0.0)
    with pytest.raises(ValueError):
        poison.flip_labels(ds, 0.1, direction="sideways")


def test_gate_promote_block_and_fail_closed():
    good = {c["metric"]: (1.0 if c["op"] in (">=", ">") else 0.0)
            for c in gate.DEFAULT_POLICY["checks"]}
    assert gate.evaluate(good)["decision"] == "PROMOTE"
    bad = dict(good, **{"delta.train_label_rate": -0.05})
    r = gate.evaluate(bad)
    assert r["decision"] == "BLOCK" and r["failed_checks"] == ["label-rate-shift"]
    missing = dict(good)
    missing.pop("candidate.ece")
    r = gate.evaluate(missing)
    assert "calibration" in r["failed_checks"]


@pytest.mark.parametrize("policy", [
    {"checks": []},
    {"checks": [{"id": "a", "metric": "m", "op": "==", "limit": 1}]},
    {"checks": [{"id": "a", "metric": "m", "op": "<=", "limit": "1"}]},
    {"checks": [{"id": "a", "metric": "m", "op": "<="}]},
    {"checks": [{"id": "a", "metric": "m", "op": "<=", "limit": 1},
                {"id": "a", "metric": "n", "op": "<=", "limit": 1}]},
])
def test_policy_validation(policy):
    with pytest.raises(gate.PolicyError):
        gate.evaluate({"m": 0}, policy)


def test_monitoring_triggers():
    calm = gate.monitoring_triggers({"f": 0.01}, 10, 11)
    assert calm["action"] == "OK"
    assert gate.monitoring_triggers({"f": 0.9}, 10, 11)["action"] == "INVESTIGATE_DRIFT"
    assert gate.monitoring_triggers({"f": 0.01}, 10, 20)["rollback_trigger"] is True


def test_registry_flow():
    reg = Registry()
    reg.register("m1")
    reg.known_good = "m1"
    reg.register("m2")
    assert reg.promote("m2", {"decision": "BLOCK", "failed_checks": ["x"]})["serving"] == "m1"
    assert reg.promote("m1", {"decision": "PROMOTE"})["event"] == "reproduced_known_good"
    reg.register("m3")
    assert reg.promote("m3", {"decision": "PROMOTE"})["previous"] == "m1"
    assert reg.rollback_record("m3", "drift")["restore"] == "m3"
    with pytest.raises(ValueError):
        reg.register("m1")
    with pytest.raises(KeyError):
        reg.promote("zzz", {"decision": "PROMOTE"})


def test_policy_is_json_serialisable():
    json.dumps(gate.DEFAULT_POLICY)
