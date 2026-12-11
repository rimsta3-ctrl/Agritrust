import numpy as np
import pandas as pd
import pytest

from agri_anomaly.features import FeatureBuilder, dew_point
from agri_anomaly.stress import StressSimulator, event_table, humidity_for_dew_point


@pytest.fixture(scope="module")
def neighbours(cfg, grid):
    return FeatureBuilder.from_config(cfg, "5min").fit(grid).nb_


def _inject(cfg, grid, neighbours, scenario, level, n=3, seed=4):
    sim = StressSimulator(cfg["stress"], cfg["data"]["variables"], "5min", neighbours, seed=seed)
    return sim.inject(grid, "test", scenario, level, n)


def test_inverse_magnus_gives_back_the_humidity():
    t = np.array([5.0, 18.0, 30.0])
    h = np.array([95.0, 60.0, 35.0])
    td = dew_point(pd.Series(t), pd.Series(h)).to_numpy()
    assert np.allclose(humidity_for_dew_point(t, td), h, atol=1e-6)


def test_dewpoint_preserving_moves_temperature_but_not_the_dew_point(cfg, grid, neighbours):
    frame, events = _inject(cfg, grid, neighbours, "dewpoint_preserving", 1.0)
    assert len(events) == 3
    rows = frame[frame["label"] == 1]
    assert (rows["temperature"] - rows["temperature_clean"]).abs().min() > 0
    before = dew_point(rows["temperature_clean"], rows["humidity_clean"])
    after = dew_point(rows["temperature"], rows["humidity"])
    assert np.allclose(before, after, atol=1e-6)


@pytest.mark.parametrize("k", [0, 2, 4])
def test_coordinated_offset_moves_target_and_k_neighbours_together(cfg, grid, neighbours, k):
    frame, events = _inject(cfg, grid, neighbours, "coordinated_offset", k)
    for _, grp in events.groupby("group"):
        assert len(grp) == k + 1 and (grp["role"] == "target").sum() == 1
        assert grp["start"].nunique() == 1 and grp["end"].nunique() == 1
        assert grp["shift"].nunique() == 1
        target = grp.loc[grp["role"] == "target"].iloc[0]
        var = target["variables"]
        nbs = [t for t, _, _ in neighbours[var][target["sensor_id"]]][:k]
        assert set(grp.loc[grp["role"] == "accomplice", "sensor_id"]) == set(nbs)


def test_radio_spoofing_raises_rssi_only_inside_the_attack(cfg, grid, neighbours):
    frame, events = _inject(cfg, grid, neighbours, "radio_spoofing", 20)
    bad = frame["label"] == 1
    jump = frame["rssi"] - frame["rssi_clean"]
    assert np.allclose(jump[bad].dropna(), 20)
    assert np.allclose(jump[~bad].dropna(), 0)
    assert (frame.loc[bad, "snr"] <= frame["snr_clean"].max() + 1e-9).all()


def test_stealthy_drift_grows_to_its_level(cfg, grid, neighbours):
    frame, events = _inject(cfg, grid, neighbours, "stealthy_drift", 0.5)
    for _, ev in events.iterrows():
        rows = frame[frame["event_id"] == ev["event_id"]]
        gap = (rows[ev["variables"]] - rows[f"{ev['variables']}_clean"]).abs().to_numpy()
        assert np.all(np.diff(gap) >= -1e-9) and gap[-1] > gap[0]


def test_event_table_counts_detection_and_delay(cfg, grid, neighbours):
    frame, events = _inject(cfg, grid, neighbours, "temperature_offset", 1.0, n=2)
    pred = np.zeros(len(frame), dtype=int)
    first = events.iloc[0]
    rows = np.flatnonzero(frame["event_id"].to_numpy() == first["event_id"])
    pred[rows[2]] = 1                            # flag the third point of the first event only
    pred[rows[5:8]] = 1                          # and a run of 3 consecutive points
    clean = np.zeros(len(frame), dtype=int)
    clean[rows[0]] = 1                           # one chance alert on the clean data
    tab = event_table(frame, pred, events, "5min", pred_clean=clean, min_run=3)
    one = tab.set_index("event_id").loc[first["event_id"]]
    assert one["detected"] == 1 and one["delay_min"] == 10
    assert one["sustained"] == 1 and one["sustained_delay_min"] == 25 and one["longest_run"] == 3
    assert one["chance_detected"] == 1 and one["chance_sustained"] == 0
    assert tab["detected"].sum() == 1
