"""ALERT LAYER (phase 3): from flagged readings to incidents an operator can act on.

    incidents          consecutive alerts on the same sensor (less than `merge_gap` apart) form one incident,
                       with a start, an end, a number of alerts, a maximum score and a type (most frequent
                       stage-2 type among its alerts). An incident is shown once it has `min_alerts` alerts.
    clues              the two or three features that deviate most at the incident's strongest reading,
                       written as plain sentences. Unsupervised models and rules: features ranked by how far
                       they are from their normal value (median and spread on clean training data). XGBoost:
                       features ranked by their contribution to the score (SHAP values built into xgboost).
    alarm budget       a threshold that gives at most N false alarms per sensor and per day on validation.
    second line        optional: also alert when the z-score rule (greenhouse-wide median) passes a strict
                       threshold, chosen on validation by scripts/07_stress_tests.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import choose_threshold

NAMES = {"temperature": ("Temperature", "°C"), "humidity": ("Humidity", "%RH"), "dewpoint": ("Dew point", "°C")}


# ============================================================================ incidents
def incident_ids(timestamps: pd.Series, sensors: pd.Series, flagged: np.ndarray, merge_gap: str = "30min") -> np.ndarray:
    """Incident id of every row (-1 = no alert). Rows must be sorted by sensor and time."""
    flagged = np.asarray(flagged, dtype=bool)
    ids = np.full(len(flagged), -1)
    if not flagged.any():
        return ids
    idx = np.flatnonzero(flagged)
    ts = pd.to_datetime(pd.Series(timestamps).to_numpy()[idx])
    sid = pd.Series(sensors).to_numpy()[idx]
    gap = np.r_[np.inf, np.asarray((ts[1:] - ts[:-1]) / pd.Timedelta("1s"), dtype=float)]
    new = (gap > pd.Timedelta(merge_gap).total_seconds()) | np.r_[True, sid[1:] != sid[:-1]]
    ids[idx] = np.cumsum(new) - 1
    return ids


def incidents(df: pd.DataFrame, flagged: np.ndarray, scores: np.ndarray, types: np.ndarray | None = None,
              merge_gap: str = "30min", min_alerts: int = 1) -> tuple[pd.DataFrame, np.ndarray]:
    """Table of incidents (one row each) and the incident id of every row (-1 if none or too short)."""
    ids = incident_ids(df["timestamp"], df["sensor_id"], flagged, merge_gap)
    if (ids < 0).all():
        return pd.DataFrame(columns=["incident", "sensor_id", "start", "end", "alerts", "duration_min",
                                     "max_score", "peak_row", "type"]), ids
    rows = np.flatnonzero(ids >= 0)
    t = pd.DataFrame({"incident": ids[rows], "row": rows, "sensor_id": df["sensor_id"].to_numpy()[rows],
                      "timestamp": pd.to_datetime(df["timestamp"].to_numpy()[rows]),
                      "score": np.asarray(scores)[rows],
                      "type": (np.asarray(types)[rows] if types is not None else "anomaly")})
    g = t.groupby("incident")
    inc = pd.DataFrame({"sensor_id": g["sensor_id"].first(), "start": g["timestamp"].min(), "end": g["timestamp"].max(),
                        "alerts": g.size(), "max_score": g["score"].max(),
                        "peak_row": t.loc[g["score"].idxmax(), "row"].to_numpy(),
                        "type": g["type"].agg(lambda x: x.value_counts().index[0])}).reset_index()
    inc["duration_min"] = (inc["end"] - inc["start"]) / pd.Timedelta("1min")
    keep = inc["alerts"] >= min_alerts
    ids = np.where(np.isin(ids, inc.loc[keep, "incident"]), ids, -1)
    return inc[keep].reset_index(drop=True), ids


def incident_metrics(F: pd.DataFrame, flagged: np.ndarray, merge_gap: str = "30min", min_alerts: int = 1) -> dict:
    """False incidents per day (no overlap with any attack) and share of attack events covered by an incident."""
    inc, ids = incidents(F, flagged, np.zeros(len(F)), None, merge_gap, min_alerts)
    ev = F["event_id"].to_numpy()
    days = (F["timestamp"].max() - F["timestamp"].min()) / pd.Timedelta("1D")
    touched = pd.Series(ev[ids >= 0] >= 0).groupby(ids[ids >= 0]).any() if (ids >= 0).any() else pd.Series(dtype=bool)
    found = np.unique(ev[(ids >= 0) & (ev >= 0)])
    n_events = len(np.unique(ev[ev >= 0]))
    normal = F["label"].to_numpy() == 0
    return {"alerts_per_day": float(np.asarray(flagged)[normal].sum() / days),
            "incidents_per_day": float(len(inc) / days),
            "false_incidents_per_day": float((~touched).sum() / days),
            "events_found": float(len(found) / n_events) if n_events else np.nan}


# ============================================================================ clues
def _times(value: float) -> str:
    a = abs(value)
    return "more than 100 times" if a >= 100 else (f"{a:.0f} times" if a >= 10 else f"{a:.1f} times")


class ClueExplainer:
    """Turns the features of a suspicious reading into short sentences."""

    def __init__(self, freq: str = "5min"):
        self.freq = freq
        self.med_: dict = {}
        self.mad_: dict = {}

    def fit(self, F_clean: pd.DataFrame, names: list[str]) -> "ClueExplainer":
        for c in names:
            x = F_clean[c].to_numpy(float)
            med = float(np.median(x))
            self.med_[c] = med
            self.mad_[c] = max(1.4826 * float(np.median(np.abs(x - med))), 1e-6)
        return self

    def deviation(self, row: pd.Series, cols: list[str]) -> pd.Series:
        return pd.Series({c: (float(row[c]) - self.med_[c]) / self.mad_[c] for c in cols if c in self.med_})

    def sentence(self, feature: str, value: float) -> str | None:
        step = pd.Timedelta(self.freq) / pd.Timedelta("1min")
        for v, (name, unit) in NAMES.items():
            if not feature.startswith(v + "_"):
                continue
            kind = feature[len(v) + 1:]
            side = "above" if value >= 0 else "below"
            if kind == "nres":
                if v == "dewpoint":
                    return (f"Dew point is {side} what the neighbours predict, by {_times(value)} its usual spread: "
                            f"temperature and humidity no longer agree")
                return f"{name} is {side} what its neighbours predict, by {_times(value)} its usual spread"
            if kind == "nres_s":
                return f"{name} has stayed {side} its neighbours for 30 min ({_times(value)} its usual spread)"
            if kind == "nres_l":
                return f"{name} has drifted {side} its neighbours over 3 h ({_times(value)} its usual spread)"
            if kind == "ndiff":
                return f"{name} moved differently from its neighbours ({_times(value)} its usual spread)"
            if kind == "flat":
                n = int(round(np.expm1(value)))
                return f"{name} has not changed for {n} readings ({n * step:.0f} min)" if n >= 2 else None
            if kind == "std_s":
                return f"{name} is unusually {'noisy' if value > self.med_.get(feature, 0) else 'flat'} over the last 30 min"
            if kind == "diff":
                return f"{name} jumped by {value:+.2f} {unit} since the previous reading"
            if kind == "xdev":
                return f"{name} is {value:+.2f} {unit} away from the greenhouse median (usual gap removed)"
            if kind == "xdev_mean":
                return f"{name} has been away from the greenhouse median for 3 h ({value:+.2f} {unit} on average)"
            if kind == "z":
                return f"{name} is {value:+.1f} std away from its own last 3 hours"
            if kind == "dev_med":
                return f"{name} is {value:+.2f} {unit} away from its own median of the last 3 hours"
            if kind in ("xdiff", "xcorr", "std_l"):
                return {"xdiff": f"{name} moved alone: {value:+.2f} {unit} more than the other sensors",
                        "xcorr": f"{name} no longer moves with the other sensors (correlation {value:+.2f})",
                        "std_l": f"{name} variability over 3 h is unusual"}[kind]
        if feature == "rssi_dev":
            return f"Radio signal {value:+.0f} dB from its recent level (relocated or fake node?)"
        if feature == "snr_dev":
            return f"Signal-to-noise ratio {value:+.1f} dB from its recent level"
        return None

    def explain(self, row: pd.Series, model, top: int = 3) -> list[str]:
        """Plain-word clues for one reading, ranked for this model."""
        cols = [c for c in (getattr(model, "feature_names", None) or []) if c in row.index]
        if not cols:
            cols = [c for c in row.index if c in self.med_]
        contrib = None
        booster = getattr(getattr(model, "model", None), "get_booster", None)
        if booster is not None:                       # XGBoost: SHAP contributions to this reading's score
            import xgboost as xgb

            X = xgb.DMatrix(row[cols].to_numpy(float).reshape(1, -1), feature_names=None)
            contrib = pd.Series(booster().predict(X, pred_contribs=True)[0][:-1], index=cols)
            order = contrib[contrib > 0].sort_values(ascending=False).index
        else:
            order = self.deviation(row, cols).abs().sort_values(ascending=False).index
        out = []
        for c in order:
            text = self.sentence(c, float(row[c]))
            if text and text not in out:
                out.append(text)
            if len(out) >= top:
                break
        return out


# ============================================================================ thresholds
def budget_threshold(scores_val: np.ndarray, y_val: np.ndarray, alarms_per_sensor_day: float, freq: str = "5min") -> float:
    """Threshold giving at most `alarms_per_sensor_day` false alarms per sensor and per day on validation."""
    per_day = pd.Timedelta("1D") / pd.Timedelta(freq)
    return choose_threshold(scores_val, y_val, "fpr", min(1.0, alarms_per_sensor_day / per_day))


def with_second_line(flagged: np.ndarray, zscores: np.ndarray, z_threshold: float | None) -> np.ndarray:
    """Also alert when the greenhouse-wide z-score check passes its strict threshold."""
    if z_threshold is None:
        return np.asarray(flagged, dtype=bool)
    return np.asarray(flagged, dtype=bool) | (np.asarray(zscores) >= z_threshold)
