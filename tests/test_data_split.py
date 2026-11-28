import pytest

from detassure import data, split


def test_generate_is_deterministic():
    a = data.generate(5, 50, seed=3)
    b = data.generate(5, 50, seed=3)
    assert a.digest() == b.digest()
    assert data.generate(5, 50, seed=4).digest() != a.digest()


def test_low_base_rate_and_schema():
    ds = data.generate(20, 200, seed=7)
    assert 0.005 < ds.base_rate() < 0.06
    row = ds.rows[0]
    for f in data.FEATURES + ["day", "event_id", "label"]:
        assert f in row
    assert set(data.DATA_DICTIONARY) >= set(data.FEATURES)


def test_generate_rejects_bad_sizes():
    with pytest.raises(ValueError):
        data.generate(1, 10)
    with pytest.raises(ValueError):
        data.generate(5, 0)


def test_feature_vector_log_transforms_distance():
    row = {f: 0 for f in data.FEATURES}
    row["geo_distance_km"] = 0.0
    assert data.feature_vector(row)[data.FEATURES.index("geo_distance_km")] == 0.0


def test_temporal_split_has_no_future_leakage():
    ds = data.generate(10, 30, seed=1)
    tr, te = split.temporal_split(ds, 7)
    assert max(r["day"] for r in tr.rows) < min(r["day"] for r in te.rows)
    assert len(tr.rows) + len(te.rows) == len(ds.rows)
    desc = split.describe_split(tr, te)
    assert desc["cutoff_day"] == 6 and desc["train_hash"].startswith("sha256:")


def test_leakage_is_detected():
    ds = data.generate(6, 20, seed=1)
    tr = data.subset(ds, [r for r in ds.rows if r["day"] <= 4])
    te = data.subset(ds, [r for r in ds.rows if r["day"] >= 4])
    with pytest.raises(split.LeakageError):
        split.assert_no_leakage(tr, te)


def test_random_row_split_would_leak():
    ds = data.generate(6, 20, seed=1)
    tr = data.subset(ds, ds.rows[::2])
    te = data.subset(ds, ds.rows[1::2])
    with pytest.raises(split.LeakageError):
        split.assert_no_leakage(tr, te)


@pytest.mark.parametrize("days", [0, 6, 99])
def test_split_rejects_bad_train_days(days):
    with pytest.raises(ValueError):
        split.temporal_split(data.generate(6, 10), days)
