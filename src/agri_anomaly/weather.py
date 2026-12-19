"""Outside weather as a context reference (phase 3, step 5).

Idea: the virtual sensor compares a sensor with its neighbours, so a group of colluding neighbours can move the
reference with the attack (stress test "coordinated offset"). The outside weather is a reference an attacker on the
greenhouse network cannot touch. For each sensor and variable (temperature, humidity, dew point), a linear model
fitted on CLEAN training data predicts the reading from the outside weather of the last full hour (past only) and
the time of day. The residual, standardised per sensor and 3-hour slot like the virtual sensor, is the feature
`<variable>_wres`.

Weather source: Open-Meteo historical weather API (ERA5-based reanalysis, hourly, UTC), free, no key.
`fetch_open_meteo` downloads it; the workspace copy lives in data/external/.
"""
from __future__ import annotations

import io
import logging
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .features import dew_point

log = logging.getLogger("agri_anomaly.weather")
OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "shortwave_radiation"]
SHORT = {"temperature_2m": "t_out", "relative_humidity_2m": "rh_out", "dew_point_2m": "td_out",
         "shortwave_radiation": "sw"}


def fetch_open_meteo(path: str | Path, latitude: float, longitude: float, start: str, end: str) -> Path:
    """Download hourly weather (UTC) as CSV. Needs internet access; run once, the file is then reused."""
    q = urllib.parse.urlencode({"latitude": latitude, "longitude": longitude, "start_date": start,
                                "end_date": end, "hourly": ",".join(HOURLY), "timezone": "GMT", "format": "csv"})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{OPEN_METEO}?{q}", timeout=60) as r:
        path.write_bytes(r.read())
    log.info("Weather downloaded to %s", path)
    return path


def read_weather(path: str | Path) -> pd.DataFrame:
    """Open-Meteo CSV (3 header lines of metadata, then the hourly table) -> hourly frame indexed by UTC time."""
    text = Path(path).read_text(encoding="utf-8")
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("time"))
    w = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    w.columns = ["time"] + [SHORT[c.split(" (")[0]] for c in w.columns[1:]]
    w["time"] = pd.to_datetime(w["time"])
    return w.set_index("time").sort_index()


def predictors(w: pd.DataFrame) -> pd.DataFrame:
    """Hourly predictors, each known at the END of its hour: outside temperature and dew point, radiation over the
    last hour and the last 3 hours (the greenhouse heats up with a delay)."""
    p = w[["t_out", "td_out", "sw"]].copy()
    p["sw_3h"] = w["sw"].rolling(3, min_periods=1).mean()
    return p


def best_lag(greenhouse_median: pd.Series, w: pd.DataFrame, lags=range(-3, 4)) -> tuple[int, pd.Series]:
    """Clock offset (hours) between the sensor timestamps and UTC: the lag that best lines up the daily cycle of
    the greenhouse median temperature with the solar radiation (both minus their daily mean). Fit on train only."""
    gm = greenhouse_median.resample("h").mean()
    corr = {}
    for lag in lags:
        sw = w["sw"].copy()
        sw.index = sw.index + pd.Timedelta(hours=lag)
        j = pd.concat([gm.rename("gh"), sw.rename("sw")], axis=1, sort=True).dropna()
        d = j - j.groupby(j.index.date).transform("mean")
        corr[lag] = float(d["gh"].corr(d["sw"]))
    s = pd.Series(corr, name="correlation")
    return int(s.idxmax()), s


class WeatherContext:
    """Per-sensor linear model: reading ~ outside weather (last full hour) + time of day, fitted on clean train."""

    def __init__(self, weather: pd.DataFrame, lag_hours: int = 0, hour_bucket: int = 3,
                 variables=("temperature", "humidity", "dewpoint")):
        self.weather, self.lag_hours, self.hour_bucket, self.variables = weather, int(lag_hours), hour_bucket, \
            list(variables)
        self.coef_: dict = {}
        self.stats_: dict = {}
        self.fit_r2_: dict = {}

    # -- design matrix
    def _aligned(self, ts: pd.Series) -> pd.DataFrame:
        """Weather known at each timestamp: the last hourly value at or before (timestamp - lag) -> past only."""
        p = predictors(self.weather).reset_index().rename(columns={"time": "timestamp"})
        p["timestamp"] = (p["timestamp"] + pd.Timedelta(hours=self.lag_hours)).astype("datetime64[ns]")
        key = pd.DataFrame({"timestamp": pd.to_datetime(ts.to_numpy()).astype("datetime64[ns]"),
                            "_row": np.arange(len(ts))})
        out = pd.merge_asof(key.sort_values("timestamp"), p, on="timestamp", direction="backward")
        return out.sort_values("_row").drop(columns=["_row", "timestamp"]).reset_index(drop=True)

    def _design(self, df: pd.DataFrame) -> np.ndarray:
        a = self._aligned(df["timestamp"])
        h = df["timestamp"].dt.hour.to_numpy() + df["timestamp"].dt.minute.to_numpy() / 60
        cols = [np.ones(len(df)), a["t_out"], a["td_out"], a["sw"] / 100, a["sw_3h"] / 100,
                np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                np.sin(4 * np.pi * h / 24), np.cos(4 * np.pi * h / 24)]
        return np.column_stack([np.asarray(c, float) for c in cols])

    @staticmethod
    def _values(df: pd.DataFrame, v: str) -> np.ndarray:
        if v == "dewpoint":
            return dew_point(df["temperature"], df["humidity"]).to_numpy(float)
        return df[v].to_numpy(float)

    # -- fit / transform
    def fit(self, df_clean: pd.DataFrame) -> "WeatherContext":
        df = df_clean.sort_values(["sensor_id", "timestamp"]).reset_index(drop=True)
        X = self._design(df)
        bucket = (df["timestamp"].dt.hour // self.hour_bucket).to_numpy()
        for v in self.variables:
            y = self._values(df, v)
            coef, stats, ss_res, ss_tot = {}, {}, 0.0, 0.0
            for sid, idx in df.groupby("sensor_id").indices.items():
                ok = idx[np.isfinite(y[idx]) & np.isfinite(X[idx]).all(axis=1)]
                if len(ok) < 288:
                    continue
                b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
                coef[sid] = b
                r = y[ok] - X[ok] @ b
                ss_res += float((r ** 2).sum())
                ss_tot += float(((y[ok] - y[ok].mean()) ** 2).sum())
                st = {}
                for bk in np.unique(bucket[ok]):
                    rb = r[bucket[ok] == bk]
                    med = float(np.median(rb))
                    st[int(bk)] = (med, max(1.4826 * float(np.median(np.abs(rb - med))), 1e-3))
                stats[sid] = st
            self.coef_[v], self.stats_[v] = coef, stats
            self.fit_r2_[v] = 1 - ss_res / ss_tot if ss_tot else np.nan
        return self

    def expected(self, df: pd.DataFrame, v: str) -> np.ndarray:
        X = self._design(df)
        out = np.full(len(df), np.nan)
        for sid, idx in df.groupby("sensor_id").indices.items():
            if sid in self.coef_[v]:
                out[idx] = X[idx] @ self.coef_[v][sid]
        return out

    def transform(self, F: pd.DataFrame) -> pd.DataFrame:
        """Add `<variable>_wres` columns to a feature frame (needs timestamp, sensor_id, temperature, humidity)."""
        F = F.copy()
        bucket = (F["timestamp"].dt.hour // self.hour_bucket).to_numpy()
        sid = F["sensor_id"].to_numpy()
        for v in self.variables:
            r = self._values(F, v) - self.expected(F, v)
            med = np.array([self.stats_[v].get(s, {}).get(int(b), (0.0, 1.0))[0] for s, b in zip(sid, bucket)])
            mad = np.array([self.stats_[v].get(s, {}).get(int(b), (0.0, 1.0))[1] for s, b in zip(sid, bucket)])
            F[f"{v}_wres"] = np.nan_to_num((r - med) / mad).astype("float32")
        return F

    @property
    def feature_names(self) -> list[str]:
        return [f"{v}_wres" for v in self.variables]
