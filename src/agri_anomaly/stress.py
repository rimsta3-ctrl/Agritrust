"""STRESS TESTS (phase 3): attacks that are harder than the seven v2 scenarios.

They are only used to TEST the frozen v2 models (scripts/07_stress_tests.py); they never enter training.
Each scenario has several difficulty levels, so the results show where detection breaks:

    coordinated_offset   the target sensor AND k of its 5 virtual-sensor neighbours are shifted by the same
                         amount at the same time. level = k (0 = target alone, like the v2 offset).
    dewpoint_preserving  the temperature is shifted and the humidity is recomputed so that the dew point stays
                         exactly the same (inverse Magnus formula). level = shift in units of the sensor's std.
    temperature_offset   control for dewpoint_preserving: the same temperature shift, humidity untouched.
    radio_spoofing       a fake node sends fabricated (injection) or replayed values, and its radio signal
                         is stronger: RSSI + level dB, SNR + level/2 dB (capped at the highest SNR observed).
                         level 0 = the v2 injection / replay, without any radio change.
    stealthy_drift       a smaller and slower drift than in v2. level = final bias in units of the std.

Every affected sensor gets its own event_id; sensors attacked together share a `group` id, and the attacked
sensor of interest has role "target" (accomplices of a coordinated attack have role "accomplice").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .attacks import AttackSimulator
from .features import dew_point
from .utils import to_steps

MAGNUS_B, MAGNUS_C = 17.62, 243.12


def humidity_for_dew_point(temperature: np.ndarray, dewpoint: np.ndarray) -> np.ndarray:
    """Relative humidity (%) that gives `dewpoint` at `temperature` (inverse of the Magnus formula)."""
    gamma = MAGNUS_B * dewpoint / (MAGNUS_C + dewpoint)
    return 100.0 * np.exp(gamma - MAGNUS_B * temperature / (MAGNUS_C + temperature))


class StressSimulator(AttackSimulator):
    """Injects one stress scenario at one difficulty level into a clean split."""

    def __init__(self, cfg_stress: dict, variables: list[str], freq: str, neighbours: dict, seed: int = 0):
        super().__init__({"scenarios": {}, "min_gap": cfg_stress.get("min_gap", "3h")}, variables, freq, seed)
        self.stress = cfg_stress["scenarios"]
        self.neighbours = neighbours          # FeatureBuilder.nb_: variable -> sensor -> [(neighbour, a, b), ...]

    # ------------------------------------------------------------------ setup
    def _prepare(self, df: pd.DataFrame) -> None:
        super()._prepare(df)
        self.net_cols = [c for c in ("rssi", "snr") if c in self.df.columns]
        self.net = {c: self.df[c].to_numpy(dtype=float).copy() for c in self.net_cols}
        self.net_clean = {c: self.df[c].to_numpy(dtype=float).copy() for c in self.net_cols}
        self.ts = {sid: self.df["timestamp"].to_numpy()[a:b] for sid, (a, b) in self.slices.items()}
        self.stress_events: list[dict] = []
        self._group = 0

    def _frame(self) -> pd.DataFrame:
        out = super()._frame()
        for c in self.net_cols:
            out[f"{c}_clean"] = self.net_clean[c]
            out[c] = self.net[c]
        return out

    def _row(self, sid: str, t: np.datetime64) -> int | None:
        """Row of time t inside this sensor's slice, or None if the sensor has no step at t."""
        ts = self.ts[sid]
        r = int(np.searchsorted(ts, t))
        return r if r < len(ts) and ts[r] == t else None

    # ------------------------------------------------------------------ public API
    def inject(self, df: pd.DataFrame, split: str, scenario: str, level: float, n_events: int
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
        self._prepare(df)
        spec = self.stress[scenario]
        dmin, dmax = (to_steps(d, self.freq) for d in spec["duration"])
        sensors = list(self.slices)
        done = 0
        for _ in range(n_events * 300):
            if done >= n_events:
                break
            sid = sensors[self.rng.integers(len(sensors))]
            n = int(self.rng.integers(dmin, dmax + 1))
            if self._try(split, scenario, spec, float(level), sid, n):
                done += 1
        events = pd.DataFrame(self.stress_events)
        return self._frame(), events

    # ------------------------------------------------------------------ placement
    def _try(self, split, scenario, spec, level, sid, n) -> bool:
        a, b = self.slices[sid]
        if scenario in ("coordinated_offset", "stealthy_drift", "temperature_offset", "dewpoint_preserving"):
            if scenario == "coordinated_offset" or scenario == "stealthy_drift":
                var = self.variables[self.rng.integers(len(self.variables))]
            else:
                var = "temperature"
            vars_ = ["temperature", "humidity"] if scenario == "dewpoint_preserving" else [var]
            back = 0
        else:                                   # radio_spoofing: the whole message is fake
            payload = spec.get("payload", ["injection", "replay"])
            payload = payload[self.rng.integers(len(payload))]
            vars_, var = list(self.variables), None
            back = int(self.rng.integers(1, 8)) * self.steps_per_day if payload == "replay" else 0
        if b - a < n + back + 2:
            return False
        r = int(self.rng.integers(max(1, back), b - a - n + 1))
        if not self._window_ok(sid, r, n, vars_, back):
            return False

        group = self._group
        self._group += 1
        sign = float(self.rng.choice([-1.0, 1.0]))
        if scenario == "coordinated_offset":
            k = int(level)
            accomplices = [t for t, _, _ in self.neighbours[var].get(sid, [])][:k]
            if len(accomplices) < k:
                return False
            t0 = self.ts[sid][r]
            rows = {}
            for t in accomplices:
                rt = self._row(t, t0) if t in self.slices else None
                if rt is None or rt + n > self.slices[t][1] - self.slices[t][0] or not self._window_ok(t, rt, n, [var]):
                    return False
                rows[t] = rt
            shift = sign * spec.get("intensity", 1.0) * self.stats[sid][var]["std"]
            self._offset(split, scenario, sid, r, n, var, shift, group, "target", level)
            for t, rt in rows.items():
                self._offset(split, scenario, t, rt, n, var, shift, group, "accomplice", level)
        elif scenario == "temperature_offset":
            shift = sign * level * self.stats[sid]["temperature"]["std"]
            self._offset(split, scenario, sid, r, n, "temperature", shift, group, "target", level)
        elif scenario == "dewpoint_preserving":
            self._dewpoint_preserving(split, sid, r, n, sign * level, group, level)
        elif scenario == "stealthy_drift":
            self._drift(split, sid, r, n, var, sign * level, group, level)
        else:
            self._radio(split, sid, r, n, payload, back, level, group)
        return True

    # ------------------------------------------------------------------ scenarios
    def _label(self, split, scenario, sid, i0, i1, vars_, group, role, level, params=None):
        eid = self._next_id
        self._next_id += 1
        cat = self.stress[scenario]["category"]
        self.label[i0:i1] = 1
        self.category[i0:i1] = cat
        self.scenario[i0:i1] = scenario
        self.event_id[i0:i1] = eid
        a, _ = self.slices[sid]
        self.occupied[sid][i0 - a:i1 - a] = True
        ts = self.df["timestamp"]
        self.stress_events.append({"event_id": eid, "split": split, "group": group, "role": role,
                                   "sensor_id": sid, "variables": "+".join(vars_), "scenario": scenario,
                                   "category": cat, "level": level, "start": ts.iloc[i0], "end": ts.iloc[i1 - 1],
                                   "n_points": i1 - i0, **(params or {})})

    def _offset(self, split, scenario, sid, r, n, var, shift, group, role, level):
        a, _ = self.slices[sid]
        i0, i1 = a + r, a + r + n
        x = self.vals[var]
        x[i0:i1] = x[i0:i1] + shift
        if var == "humidity":
            x[i0:i1] = np.clip(x[i0:i1], 0, 100)
        self._label(split, scenario, sid, i0, i1, [var], group, role, level, {"shift": float(shift)})

    def _dewpoint_preserving(self, split, sid, r, n, signed_level, group, level):
        a, _ = self.slices[sid]
        i0, i1 = a + r, a + r + n
        T, H = self.vals["temperature"], self.vals["humidity"]
        td = dew_point(pd.Series(T[i0:i1]), pd.Series(H[i0:i1])).to_numpy()
        shift = signed_level * self.stats[sid]["temperature"]["std"]
        if np.nanmax(humidity_for_dew_point(T[i0:i1] + shift, td)) > 100:
            shift = abs(shift)        # cooling below the dew point is impossible: the attacker warms instead
        T[i0:i1] = T[i0:i1] + shift
        H[i0:i1] = humidity_for_dew_point(T[i0:i1], td)
        self._label(split, "dewpoint_preserving", sid, i0, i1, ["temperature", "humidity"], group, "target",
                    level, {"shift": float(shift)})

    def _drift(self, split, sid, r, n, var, signed_level, group, level):
        a, _ = self.slices[sid]
        i0, i1 = a + r, a + r + n
        x = self.vals[var]
        x[i0:i1] = x[i0:i1] + signed_level * self.stats[sid][var]["std"] * np.linspace(1 / n, 1.0, n)
        if var == "humidity":
            x[i0:i1] = np.clip(x[i0:i1], 0, 100)
        self._label(split, "stealthy_drift", sid, i0, i1, [var], group, "target", level)

    def _radio(self, split, sid, r, n, payload, back, level, group):
        a, _ = self.slices[sid]
        i0, i1 = a + r, a + r + n
        for v in self.variables:
            st, x = self.stats[sid][v], self.vals[v]
            if payload == "injection":           # same fabricated profile as the v2 injection
                h = self.hours[i0:i1]
                fab = np.interp(h, st["profile_h"], st["profile_v"], period=24)
                fab = fab + self.rng.normal(0, 0.5 * st["step"], n)
                fab = fab + (x[i0 - 1] - fab[0]) * np.linspace(1.0, 0.0, n)
                x[i0:i1] = fab
            else:                                 # same replay as v2: the sensor's own values, days earlier
                x[i0:i1] = self.clean[v][i0 - back:i1 - back]
            if v == "humidity":
                x[i0:i1] = np.clip(x[i0:i1], 0, 100)
        if level and "rssi" in self.net:
            self.net["rssi"][i0:i1] = self.net["rssi"][i0:i1] + level
        if level and "snr" in self.net:
            cap = float(np.nanmax(self.net_clean["snr"]))
            self.net["snr"][i0:i1] = np.minimum(self.net["snr"][i0:i1] + level / 2, cap)
        self._label(split, "radio_spoofing", sid, i0, i1, list(self.variables), group, "target", level,
                    {"payload": payload, "days_back": back // self.steps_per_day if back else 0})


# ============================================================================ evaluation helpers
def _runs(pred: np.ndarray, event_id: np.ndarray, min_run: int) -> pd.DataFrame:
    """Per event: longest run of consecutive alerts, and the position where a run first reaches min_run."""
    df = pd.DataFrame({"event_id": event_id, "pred": np.asarray(pred, dtype=int)})
    df = df[df["event_id"] >= 0]
    df["pos"] = df.groupby("event_id").cumcount()
    brk = (df["pred"] == 0) | (df["event_id"] != df["event_id"].shift())
    df["run"] = df["pred"].groupby(brk.cumsum()).cumsum()
    g = df.groupby("event_id")
    sustained_at = df[df["run"] >= min_run].groupby("event_id")["pos"].min() - (min_run - 1)
    first = df[df["pred"] == 1].groupby("event_id")["pos"].min()
    return pd.DataFrame({"detected": g["pred"].max(), "point_recall": g["pred"].mean(),
                         "longest_run": g["run"].max(), "first_alert_step": first,
                         "sustained_step": sustained_at})


def event_table(F: pd.DataFrame, pred: np.ndarray, events: pd.DataFrame, freq: str,
                pred_clean: np.ndarray | None = None, min_run: int = 3) -> pd.DataFrame:
    """One row per event.

    detected        at least one alert during the event
    sustained       at least `min_run` consecutive alerts (a single chance alert does not count)
    delay_min       time to the first alert; sustained_delay_min: time to the first sustained run
    chance_*        the same on the CLEAN data over the same rows (`pred_clean`): what a detector flags there
                    by chance, i.e. the share of events that would look "detected" with no attack at all
    """
    eid = F["event_id"].to_numpy()
    out = _runs(pred, eid, min_run)
    out["sustained"] = (out["longest_run"] >= min_run).astype(int)
    step_min = pd.Timedelta(freq) / pd.Timedelta("1min")
    out["delay_min"] = out["first_alert_step"] * step_min
    out["sustained_delay_min"] = out["sustained_step"] * step_min
    if pred_clean is not None:
        ch = _runs(pred_clean, eid, min_run)
        out["chance_detected"] = ch["detected"]
        out["chance_sustained"] = (ch["longest_run"] >= min_run).astype(int)
    out = out.drop(columns=["first_alert_step", "sustained_step"]).reset_index()
    return events.merge(out, on="event_id", how="left")
