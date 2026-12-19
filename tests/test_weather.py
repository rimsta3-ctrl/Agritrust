import numpy as np
import pandas as pd

from agri_anomaly.weather import WeatherContext, best_lag, read_weather


def _weather(days=10):
    t = pd.date_range("2020-06-01", periods=24 * days, freq="h")
    h = t.hour.to_numpy()
    sw = np.clip(np.sin(np.pi * (h - 5) / 14), 0, None) * 700          # sun between 05:00 and 19:00 UTC
    t_out = 12 + 6 * np.sin(np.pi * (h - 9) / 12)
    return pd.DataFrame({"t_out": t_out, "rh_out": 80 - 2 * t_out, "td_out": t_out - 5, "sw": sw},
                        index=pd.Index(t, name="time"))


def _greenhouse(w, sensors=("A", "B"), shift_h=0):
    ts = pd.date_range(w.index[0], w.index[-1], freq="5min")
    hourly = w.reindex(ts, method="ffill")
    rows = []
    for k, s in enumerate(sensors):
        temp = 18 + 0.5 * hourly["t_out"].to_numpy() + 0.01 * hourly["sw"].to_numpy() + k
        rows.append(pd.DataFrame({"timestamp": ts + pd.Timedelta(hours=shift_h), "sensor_id": s,
                                  "temperature": temp, "humidity": 70 - temp}))
    return pd.concat(rows, ignore_index=True)


def test_read_open_meteo_csv(tmp_path):
    p = tmp_path / "w.csv"
    p.write_text("latitude,longitude,elevation,utc_offset_seconds,timezone,timezone_abbreviation\n"
                 "51.49,4.73,13.0,0,GMT,GMT\n\n"
                 "time,temperature_2m (°C),relative_humidity_2m (%),dew_point_2m (°C),shortwave_radiation (W/m²)\n"
                 "2020-04-01T00:00,-0.4,89,-2.0,0.0\n2020-04-01T01:00,-0.8,90,-2.2,0.0\n", encoding="utf-8")
    w = read_weather(p)
    assert list(w.columns) == ["t_out", "rh_out", "td_out", "sw"] and len(w) == 2
    assert w.index[1] == pd.Timestamp("2020-04-01 01:00") and w["t_out"].iloc[1] == -0.8


def test_best_lag_finds_a_clock_shift():
    w = _weather()
    ts = pd.date_range(w.index[0], w.index[-1], freq="5min")
    sun = w["sw"].reindex(ts, method="ffill").to_numpy()
    gh = pd.Series(18 + 0.01 * sun, index=ts + pd.Timedelta(hours=2))      # clock 2 h ahead of UTC
    lag, corr = best_lag(gh, w)
    assert lag == 2 and corr.idxmax() == 2


def test_weather_is_used_past_only():
    w = _weather()
    ctx = WeatherContext(w)
    ts = pd.Series(pd.to_datetime(["2020-06-02 10:55", "2020-06-02 11:00"]))
    a = ctx._aligned(ts)
    assert a["t_out"].iloc[0] == w.loc["2020-06-02 10:00", "t_out"]      # not 11:00, which is still in the future
    assert a["t_out"].iloc[1] == w.loc["2020-06-02 11:00", "t_out"]


def test_residual_is_small_on_normal_data_and_large_on_a_shift():
    w = _weather()
    gh = _greenhouse(w)
    ctx = WeatherContext(w, variables=("temperature",)).fit(gh)
    assert ctx.fit_r2_["temperature"] > 0.95
    F = gh.copy()
    F.loc[(F["sensor_id"] == "A") & (F["timestamp"].dt.day == 5), "temperature"] += 3.0
    F = ctx.transform(F)
    shifted = (F["sensor_id"] == "A") & (F["timestamp"].dt.day == 5)
    assert F.loc[~shifted, "temperature_wres"].abs().median() < 2
    assert F.loc[shifted, "temperature_wres"].abs().median() > 10 * F.loc[~shifted, "temperature_wres"].abs().median()
