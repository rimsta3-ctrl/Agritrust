import numpy as np

from agri_anomaly.features import FeatureBuilder


def _builder(cfg, grid):
    return FeatureBuilder.from_config(cfg, "5min").fit(grid)


def test_no_future_leakage(cfg, grid):
    """Changing the future must not change any feature of the past."""
    fb = _builder(cfg, grid)
    base = fb.transform(grid, keep_missing=True)
    cut = grid["timestamp"].quantile(0.7)
    modified = grid.copy()
    future = modified["timestamp"] >= cut
    modified.loc[future, "temperature"] += 10.0
    modified.loc[future & (modified["sensor_id"] == "AF17"), "humidity"] = 99.0
    after = fb.transform(modified, keep_missing=True)
    past = (base["timestamp"] < cut).to_numpy()
    cols = fb.feature_names_
    assert np.allclose(base.loc[past, cols].to_numpy(), after.loc[past, cols].to_numpy(), equal_nan=True)


def test_no_absolute_level_in_features(cfg, grid):
    fb = _builder(cfg, grid)
    fb.transform(grid)
    assert "temperature" not in fb.feature_names_ and "humidity" not in fb.feature_names_


def test_stuck_sensor_raises_flat_feature(cfg, grid):
    fb = _builder(cfg, grid)
    g = grid.copy()
    rows = g.index[(g["sensor_id"] == "AF18")][500:560]
    g.loc[rows, "temperature"] = g.loc[rows[0], "temperature"]
    F = fb.transform(g, keep_missing=True)
    assert F.loc[rows[-1], "temperature_flat"] > np.log1p(30)
    assert F.loc[rows[-1], "temperature_std_s"] < 1e-4


def test_dew_point_matches_reference_values():
    import pandas as pd
    from agri_anomaly.features import dew_point
    # 20 degC at 50 % RH -> about 9.3 degC; saturated air -> dew point = temperature
    assert abs(float(dew_point(pd.Series([20.0]), pd.Series([50.0])).iloc[0]) - 9.3) < 0.1
    assert abs(float(dew_point(pd.Series([25.0]), pd.Series([100.0])).iloc[0]) - 25.0) < 0.01


def test_virtual_sensor_flags_a_small_offset(cfg, grid):
    """A +2 degC shift on one sensor is invisible in its own history but obvious against its virtual twin."""
    fb = FeatureBuilder.from_config(cfg, "5min").fit(grid)
    assert fb.nb_ and "dewpoint_nres" in fb.transform(grid).columns
    g = grid.copy()
    rows = g.index[g["sensor_id"] == "AF19"][700:760]
    g.loc[rows, "temperature"] += 2.0
    F = fb.transform(g, keep_missing=True)
    inside = F.loc[rows, ["temperature_nres", "dewpoint_nres"]].abs().median()
    outside = F.loc[g.index[g["sensor_id"] == "AF19"][:600], ["temperature_nres", "dewpoint_nres"]].abs().median()
    assert (inside > 3 * outside).all()
