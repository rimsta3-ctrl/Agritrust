"""FEATURE LAYER: turn each (sensor, time step) row into a feature vector.

Design rules
  * Causal: rolling windows only look at the current and past steps of the same sensor.
    Cross-sensor features use the other sensors at the SAME time step, never the future.
  * Relative: no absolute level (e.g. raw temperature) is given to the models, because the test
    period (summer) is warmer than the training period (spring). Features describe deviations
    and dynamics, which stay comparable across seasons.
  * Fitted on training data only: the per-sensor "usual position relative to the others"
    (one value per sensor and hour of day) is learned on the clean training split.

Features, for each measured variable v (temperature, humidity):
    v_diff        first difference                                  -> spikes, random, jumps
    v_std_s       rolling std, short window                         -> random (high), stuck (zero)
    v_std_l       rolling std, long window
    v_dev_med     value - rolling median (long)                     -> spikes, offsets onset
    v_z           (value - rolling mean) / rolling std (long)
    v_xdev        value - median of all sensors - usual offset      -> offset, drift, injection, replay
    v_xdev_mean   rolling mean of v_xdev (long)                     -> sustained deviations (drift)
    v_xdiff       own change - median change of the other sensors   -> moves "alone"
    v_xcorr       rolling corr. of own changes with the others'     -> replay / injection decorrelate
    v_flat        log(1 + number of identical consecutive values)   -> stuck
Network context (if present): rssi_dev, snr_dev (deviation from rolling median)
Time context: hour_sin, hour_cos, gap (log of steps since the last received message)

Virtual sensor (v2, `features.neighbours`), for each variable v:
    For every sensor, its k most similar sensors are found on the clean training data (pairwise linear
    fit v_i = a + b * v_j, ranked by residual spread). At each time step every neighbour gives a
    prediction a + b * v_j; the MEDIAN of these k predictions is the "virtual sensor" (robust: one
    faulty or attacked neighbour cannot move it). The gap between the sensor and its virtual twin is
    standardised by what is usual for that sensor at that time of day (3-hour buckets, fitted on train).
    v_nres        standardised gap with the virtual sensor               -> offset, injection, replay, stuck
    v_nres_s      its mean over the short window                         -> sustained small gaps
    v_nres_l      its mean over the long window                          -> drift, long offsets
    v_ndiff       standardised gap between own change and the neighbours' -> moves "alone"
Dew point (v2, `features.dewpoint`): relative humidity depends on the LOCAL temperature, but the
amount of water vapour in the air (dew point, from temperature and humidity with the Magnus formula) is
almost the same everywhere in a well-mixed greenhouse. Its virtual-sensor features (dewpoint_nres, ...)
are the sharpest clue: an attack on either temperature or humidity alone breaks it.
Per-sensor scaling (v2, `features.per_sensor_scaling`): level-dependent features are divided by
their usual spread for that sensor (median and MAD on train), so a naturally noisy sensor is not
mistaken for an anomalous one.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .attacks import LABEL_COLUMNS
from .utils import to_steps

EPS = 1e-6


def dew_point(temperature: pd.Series, humidity: pd.Series) -> pd.Series:
    """Dew point in degC from air temperature (degC) and relative humidity (%), Magnus formula."""
    rh = humidity.clip(lower=1.0, upper=100.0)
    g = np.log(rh / 100.0) + 17.62 * temperature / (243.12 + temperature)
    return 243.12 * g / (17.62 - g)

# features divided by their usual per-sensor spread when per_sensor_scaling is on
SCALED_SUFFIXES = ("_diff", "_std_s", "_std_l", "_dev_med", "_xdev", "_xdev_mean", "_xdiff", "rssi_dev", "snr_dev")


def _groll(s: pd.Series, groups: pd.Series, window: int, how: str, min_periods: int | None = None) -> pd.Series:
    mp = min_periods or max(2, window // 3)
    return s.groupby(groups, sort=False).transform(lambda x: getattr(x.rolling(window, min_periods=mp), how)())


class FeatureBuilder:
    def __init__(self, variables: list[str], network_variables: list[str], freq: str,
                 short_window: str = "30min", long_window: str = "3h", corr_window: str = "2h",
                 neighbours: dict | None = None, per_sensor_scaling: bool = False, dewpoint: bool = False):
        self.nb_cfg = dict(neighbours or {"enabled": False})
        self.dewpoint = bool(dewpoint) and {"temperature", "humidity"} <= set(variables)
        self.per_sensor_scaling = bool(per_sensor_scaling)
        self.nb_: dict = {}
        self.nb_stats_: dict = {}
        self.scale_: dict = {}
        self.variables = list(variables)
        self.network_variables = list(network_variables)
        self.freq = freq
        self.ws = to_steps(short_window, freq)
        self.wl = to_steps(long_window, freq)
        self.wc = to_steps(corr_window, freq)
        self.offsets_: dict = {}
        self.global_offset_: dict = {}
        self.net_used_: list[str] = []
        self.feature_names_: list[str] = []

    @classmethod
    def from_config(cls, cfg: dict, freq: str) -> "FeatureBuilder":
        f = cfg["features"]
        return cls(cfg["data"]["variables"], cfg["data"].get("network_variables", []), freq,
                   f["short_window"], f["long_window"], f["corr_window"],
                   neighbours=f.get("neighbours"), per_sensor_scaling=f.get("per_sensor_scaling", False),
                   dewpoint=f.get("dewpoint", False))

    @property
    def nb_variables(self) -> list[str]:
        """Variables that get a virtual sensor (the measured ones, plus dew point when enabled)."""
        return self.variables + (["dewpoint"] if self.dewpoint else [])

    def _with_derived(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.dewpoint and "dewpoint" not in df.columns:
            df = df.assign(dewpoint=dew_point(df["temperature"], df["humidity"]))
        return df

    # ------------------------------------------------------------------ fit
    def fit(self, df_train_clean: pd.DataFrame) -> "FeatureBuilder":
        df = df_train_clean.sort_values(["sensor_id", "timestamp"])
        hour = df["timestamp"].dt.hour
        for v in self.variables:
            xdev = df[v] - df.groupby("timestamp")[v].transform("median")
            self.offsets_[v] = xdev.groupby([df["sensor_id"], hour]).median()
            self.global_offset_[v] = float(xdev.median())
        self.net_used_ = [c for c in self.network_variables if c in df.columns and df[c].notna().mean() > 0.5]
        if self.nb_cfg.get("enabled"):
            self._fit_neighbours(self._with_derived(df))
        self.scale_ = {}
        if self.per_sensor_scaling:
            F = self.transform(df_train_clean)
            g = F["sensor_id"]
            for c in [c for c in self.feature_names_ if c.endswith(SCALED_SUFFIXES)]:
                med = F[c].groupby(g).median()
                mad = (F[c] - g.map(med)).abs().groupby(g).median() * 1.4826
                self.scale_[c] = (med, mad.clip(lower=max(1e-3, float(mad.median()) * 0.1)))
        return self

    # ------------------------------------------------------------------ virtual sensors
    def _fit_neighbours(self, df: pd.DataFrame) -> None:
        k = int(self.nb_cfg.get("k", 5))
        self.hour_bucket = int(self.nb_cfg.get("hour_bucket", 3))
        for v in self.nb_variables:
            W = df.pivot(index="timestamp", columns="sensor_id", values=v)
            X, cols = W.to_numpy(float), list(W.columns)
            nb = {}
            for i, s in enumerate(cols):
                cand = []
                for j, t in enumerate(cols):
                    m = ~np.isnan(X[:, i]) & ~np.isnan(X[:, j])
                    if i == j or m.sum() < 288:
                        continue
                    b, a = np.polyfit(X[m, j], X[m, i], 1)
                    r = X[m, i] - (a + b * X[m, j])
                    cand.append((float(1.4826 * np.median(np.abs(r - np.median(r)))), t, float(a), float(b)))
                cand.sort(key=lambda c: c[0])
                nb[s] = [(t, a, b) for _, t, a, b in cand[:k]]
            self.nb_[v] = nb
            R, dR = self._nb_residuals(W, v)
            bucket = (W.index.hour // self.hour_bucket).to_numpy()
            nb_b = 24 // self.hour_bucket
            stats = {}
            for name, M in (("r", R), ("d", dR)):
                med, mad = np.full((len(cols), nb_b), np.nan), np.full((len(cols), nb_b), np.nan)
                for i in range(len(cols)):
                    for bk in range(nb_b):
                        x = M[(bucket == bk), i]
                        x = x[~np.isnan(x)]
                        if len(x) >= 30:
                            med[i, bk] = np.median(x)
                            mad[i, bk] = 1.4826 * np.median(np.abs(x - med[i, bk]))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.where(np.isnan(med), np.nanmedian(med, axis=1, keepdims=True), med)
                    mad = np.where(np.isnan(mad), np.nanmedian(mad, axis=1, keepdims=True), mad)
                mad = np.maximum(np.nan_to_num(mad, nan=1.0), max(1e-3, float(np.nanmedian(mad)) * 0.1))
                stats[name] = (dict(zip(cols, np.nan_to_num(med))), dict(zip(cols, mad)))
            self.nb_stats_[v] = stats

    def _nb_residuals(self, W: pd.DataFrame, v: str) -> tuple[np.ndarray, np.ndarray]:
        """Gap with the virtual sensor (level) and with its change, as T x S arrays (NaN if unknown)."""
        cols = list(W.columns)
        X = W.to_numpy(float)
        dX = np.vstack([np.full((1, X.shape[1]), np.nan), np.diff(X, axis=0)])
        pos = {s: i for i, s in enumerate(cols)}
        R, dR = np.full_like(X, np.nan), np.full_like(X, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for s, nbs in self.nb_[v].items():
                if s not in pos:
                    continue
                use = [(pos[t], a, b) for t, a, b in nbs if t in pos]
                if not use:
                    continue
                P = np.column_stack([a + b * X[:, j] for j, a, b in use])
                dP = np.column_stack([b * dX[:, j] for j, a, b in use])
                R[:, pos[s]] = X[:, pos[s]] - np.nanmedian(P, axis=1)
                dR[:, pos[s]] = dX[:, pos[s]] - np.nanmedian(dP, axis=1)
        return R, dR

    def _nb_features(self, df: pd.DataFrame) -> dict:
        out = {}
        df = self._with_derived(df)
        for v in self.nb_variables:
            W = df.pivot(index="timestamp", columns="sensor_id", values=v)
            cols = list(W.columns)
            R, dR = self._nb_residuals(W, v)
            bucket = (W.index.hour // self.hour_bucket).to_numpy()
            Z = {}
            for name, M in (("r", R), ("d", dR)):
                med_t, mad_t = self.nb_stats_[v][name]
                Zm = np.full_like(M, np.nan)
                for i, s in enumerate(cols):
                    if s in med_t:
                        Zm[:, i] = (M[:, i] - med_t[s][bucket]) / mad_t[s][bucket]
                Z[name] = Zm
            rz = pd.DataFrame(Z["r"], index=W.index, columns=cols)
            arrays = {f"{v}_nres": rz.to_numpy(),
                      f"{v}_nres_s": rz.rolling(self.ws, min_periods=1).mean().to_numpy(),
                      f"{v}_nres_l": rz.rolling(self.wl, min_periods=1).mean().to_numpy(),
                      f"{v}_ndiff": Z["d"]}
            ri = W.index.get_indexer(df["timestamp"])
            ci = pd.Index(cols).get_indexer(df["sensor_id"])
            ok = (ri >= 0) & (ci >= 0)
            for name, A in arrays.items():
                col = np.full(len(df), np.nan)
                col[ok] = A[ri[ok], ci[ok]]
                out[name] = col
        return out

    # ------------------------------------------------------------------ transform
    def transform(self, df: pd.DataFrame, keep_missing: bool = False) -> pd.DataFrame:
        if not self.offsets_:
            raise RuntimeError("call fit() on the clean training split first")
        df = df.sort_values(["sensor_id", "timestamp"]).reset_index(drop=True)
        g = df["sensor_id"]
        hour = df["timestamp"].dt.hour
        feats = {}

        for v in self.variables:
            x = df[v]
            diff = x.groupby(g, sort=False).diff()
            mean_l = _groll(x, g, self.wl, "mean")
            std_l = _groll(x, g, self.wl, "std")
            med_l = _groll(x, g, self.wl, "median")
            feats[f"{v}_diff"] = diff
            feats[f"{v}_std_s"] = _groll(x, g, self.ws, "std")
            feats[f"{v}_std_l"] = std_l
            feats[f"{v}_dev_med"] = x - med_l
            feats[f"{v}_z"] = (x - mean_l) / (std_l + 0.05)

            cross_med = df.groupby("timestamp")[v].transform("median")
            idx = pd.MultiIndex.from_arrays([g, hour])
            usual = self.offsets_[v].reindex(idx).to_numpy()
            usual = np.where(np.isnan(usual), self.global_offset_[v], usual)
            xdev = x - cross_med - usual
            feats[f"{v}_xdev"] = xdev
            feats[f"{v}_xdev_mean"] = _groll(xdev, g, self.wl, "mean")

            cross_diff = diff.groupby(df["timestamp"]).transform("median")
            feats[f"{v}_xdiff"] = diff - cross_diff
            feats[f"{v}_xcorr"] = self._rolling_corr(diff, cross_diff, g, self.wc)

            same = x.eq(x.groupby(g, sort=False).shift()) & x.notna()
            block = (~same).groupby(g, sort=False).cumsum()
            run = same.astype(int).groupby([g, block], sort=False).cumsum()
            feats[f"{v}_flat"] = np.log1p(run)

        if self.nb_:
            feats.update(self._nb_features(df))

        for c in self.net_used_:
            feats[f"{c}_dev"] = df[c] - _groll(df[c], g, self.wl, "median")

        hfloat = hour + df["timestamp"].dt.minute / 60
        feats["hour_sin"] = np.sin(2 * np.pi * hfloat / 24)
        feats["hour_cos"] = np.cos(2 * np.pi * hfloat / 24)
        if "received" in df.columns:
            rec = df["received"].astype(bool)
            block = rec.groupby(g, sort=False).cumsum()
            feats["gap"] = np.log1p(rec.groupby([g, block], sort=False).cumcount())
        else:
            feats["gap"] = 0.0

        F = pd.DataFrame(feats, index=df.index).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        for c, (med, mad) in self.scale_.items():
            if c in F:
                F[c] = (F[c] - g.map(med).fillna(0.0)) / g.map(mad).fillna(1.0)
        F = F.astype("float32")
        self.feature_names_ = list(F.columns)
        meta_cols = ["timestamp", "sensor_id", *self.variables,
                     *[c for c in df.columns if c.endswith("_clean")],
                     *[c for c in LABEL_COLUMNS if c in df.columns]]
        out = pd.concat([df[meta_cols], F], axis=1)
        if not keep_missing:
            out = out[df[self.variables].notna().all(axis=1).to_numpy()].reset_index(drop=True)
        return out

    @staticmethod
    def _rolling_corr(a: pd.Series, b: pd.Series, g: pd.Series, w: int) -> pd.Series:
        a = a.fillna(0.0)
        b = b.fillna(0.0)
        ma, mb = _groll(a, g, w, "mean"), _groll(b, g, w, "mean")
        mab, maa, mbb = _groll(a * b, g, w, "mean"), _groll(a * a, g, w, "mean"), _groll(b * b, g, w, "mean")
        cov = mab - ma * mb
        va, vb = (maa - ma ** 2).clip(lower=0), (mbb - mb ** 2).clip(lower=0)
        denom = np.sqrt(va * vb)
        corr = np.where(denom > EPS, cov / np.maximum(denom, EPS), 0.0)
        return pd.Series(np.clip(corr, -1, 1), index=a.index)
