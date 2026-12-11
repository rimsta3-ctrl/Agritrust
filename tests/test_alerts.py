import numpy as np
import pandas as pd

from agri_anomaly.alerts import (ClueExplainer, budget_threshold, incident_ids, incident_metrics, incidents,
                                 with_second_line)


def _frame():
    ts = pd.date_range("2020-06-01", periods=40, freq="5min")
    df = pd.concat([pd.DataFrame({"timestamp": ts, "sensor_id": s}) for s in ("A", "B")], ignore_index=True)
    df["label"], df["event_id"] = 0, -1
    df.loc[10:14, ["label", "event_id"]] = [1, 7]          # one attack on sensor A
    return df


def test_close_alerts_form_one_incident_and_far_ones_two():
    df = _frame()
    flagged = np.zeros(len(df), dtype=bool)
    flagged[[10, 12, 14]] = True                          # 10 min apart -> one incident
    flagged[[30, 31]] = True                              # 80 min later -> a second incident
    flagged[[50]] = True                                  # other sensor -> a third one
    ids = incident_ids(df["timestamp"], df["sensor_id"], flagged, "30min")
    assert len(set(ids[ids >= 0])) == 3
    assert ids[10] == ids[14] != ids[30]
    inc, _ = incidents(df, flagged, np.arange(len(df), dtype=float), np.array(["fault"] * len(df)), "30min")
    assert inc["alerts"].tolist() == [3, 2, 1] and (inc["type"] == "fault").all()
    assert inc.loc[0, "peak_row"] == 14 and inc.loc[0, "duration_min"] == 20


def test_min_alerts_hides_short_incidents_and_metrics_count_false_ones():
    df = _frame()
    flagged = np.zeros(len(df), dtype=bool)
    flagged[[10, 11, 12]] = True                          # true incident (3 alerts)
    flagged[[30]] = True                                  # false incident (1 alert)
    inc, ids = incidents(df, flagged, np.zeros(len(df)), None, "30min", min_alerts=2)
    assert len(inc) == 1 and ids[30] == -1
    m1 = incident_metrics(df, flagged, "30min", 1)
    m2 = incident_metrics(df, flagged, "30min", 2)
    days = (df["timestamp"].max() - df["timestamp"].min()) / pd.Timedelta("1D")
    assert np.isclose(m1["false_incidents_per_day"], 1 / days) and m2["false_incidents_per_day"] == 0
    assert m1["events_found"] == m2["events_found"] == 1.0


def test_clues_rank_the_most_unusual_feature_first():
    rng = np.random.default_rng(0)
    clean = pd.DataFrame({"temperature_nres": rng.normal(0, 1, 500), "dewpoint_nres": rng.normal(0, 1, 500),
                          "humidity_flat": np.zeros(500)})
    ex = ClueExplainer("5min").fit(clean, list(clean.columns))
    row = pd.Series({"temperature_nres": 1.5, "dewpoint_nres": 7.0, "humidity_flat": np.log1p(24)})

    class Model:
        feature_names = ["temperature_nres", "dewpoint_nres", "humidity_flat"]

    clues = ex.explain(row, Model(), top=3)
    assert clues[0].startswith("Humidity has not changed for 24 readings (120 min)")
    assert clues[1].startswith("Dew point is above what the neighbours predict, by 7.0 times")
    assert "Temperature" in clues[2]


def test_budget_threshold_and_second_line():
    rng = np.random.default_rng(1)
    s = rng.normal(0, 1, 100_000)
    y = np.zeros(len(s), dtype=int)
    thr = budget_threshold(s, y, alarms_per_sensor_day=2.88, freq="5min")   # 1 % of 288 readings
    assert abs((s >= thr).mean() - 0.01) < 0.002
    f = with_second_line(np.array([True, False, False]), np.array([0.0, 12.0, 3.0]), 9.0)
    assert f.tolist() == [True, True, False]
    assert with_second_line(np.array([False]), np.array([99.0]), None).tolist() == [False]
