"""Phase 3, step 5: does the outside weather help? (Greenhouse-1 only: Greenhouse-2's location is not published.)

The virtual sensor can be fooled when several neighbours are falsified together (stress test "coordinated
offset"). The outside weather is a reference the attacker cannot touch. src/agri_anomaly/weather.py turns it into
three features, `temperature_wres`, `humidity_wres`, `dewpoint_wres`: how far each reading is from what the weather
of the last full hour and the time of day predict for that sensor (per-sensor linear model fitted on clean train,
residual standardised per sensor and 3-hour slot).

Weather: Open-Meteo historical API (ERA5-based), hourly, UTC, at Proefcentrum Hoogstraten (Meerle, Belgium), the
greenhouse named in the dataset paper. Downloaded once to data/external/ (see config.yaml > weather).

Protocol (same rule as every earlier change):
    1. clock offset between the sensor timestamps and UTC chosen on TRAIN (daily cycle vs solar radiation)
    2. Isolation Forest and XGBoost refitted with the three extra features, same settings, thresholds chosen
       on the v2 validation attacks
    3. kept only if, on VALIDATION, it improves the v2 F1 (+0.005) or the recall on the coordinated attacks with
       3-4 compromised neighbours (+0.05), without more false alarms and without losing more than 0.005 of F1.
       Because a gain of a few thousandths can be luck (where the attacks happen to fall), the v2 F1 is measured
       on 5 placements of the attacks in the validation period and the gain must hold on average AND in at
       least 4 of the 5 placements.
    4. test numbers reported for information only
Writes reports/weather/: weather_fit.csv, weather_lag.csv, weather_v2.csv, weather_coordinated.csv,
weather_reference_precision.csv, weather_val_placements.csv, weather_decision.csv, weather_summary.md, weather_fit.png. Needs the v2 pipeline (01-05) to have run.
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agri_anomaly.attacks import AttackSimulator  # noqa: E402
from agri_anomaly.config import load_config, resolve_path  # noqa: E402
from agri_anomaly.evaluate import binary_metrics, choose_threshold  # noqa: E402
from agri_anomaly.features import dew_point  # noqa: E402
from agri_anomaly.models.classical import IsolationForestDetector, XGBoostDetector  # noqa: E402
from agri_anomaly.pipeline import _feature_names, _meta, load_models, model_columns  # noqa: E402
from agri_anomaly.stress import StressSimulator, event_table  # noqa: E402
from agri_anomaly.utils import get_logger  # noqa: E402
from agri_anomaly.weather import WeatherContext, best_lag, fetch_open_meteo, read_weather  # noqa: E402

log = get_logger("weather")
STEPS_PER_DAY = 288


def weather_file(cfg) -> Path:
    wc = cfg["weather"]
    p = Path(wc["file"])
    p = p if p.is_absolute() else Path(cfg["_root"]) / p
    if not p.exists():
        log.info("Weather file missing: downloading it from Open-Meteo")
        fetch_open_meteo(p, wc["latitude"], wc["longitude"], wc["start"], wc["end"])
    return p


def coordinated_frames(cfg, fb, wctx, split, freq):
    """Coordinated-offset stress frames of one split, built with the SAME seeds as 07_stress_tests.py."""
    proc = resolve_path(cfg, "processed")
    clean = pd.read_parquet(proc / f"{split}.parquet")
    si = cfg["stress"]["splits"].index(split)
    scen = "coordinated_offset"
    ci = list(cfg["stress"]["scenarios"]).index(scen)
    spec = cfg["stress"]["scenarios"][scen]
    for li, level in enumerate(spec["levels"]):
        seed = cfg["project"]["seed"] + 10_000 * (si + 1) + 100 * ci + li
        sim = StressSimulator(cfg["stress"], cfg["data"]["variables"], freq, fb.nb_, seed=seed)
        frame, events = sim.inject(clean, split, scen, level, cfg["stress"]["events_per_level"])
        yield level, wctx.transform(fb.transform(frame)), events


def v2_placements(cfg, fb, wctx, split, freq, n):
    """The v2 attacks injected n times into a clean split. Placement 0 = the one of 02_simulate_attacks.py."""
    proc = resolve_path(cfg, "processed")
    clean = pd.read_parquet(proc / f"{split}.parquet")
    k = ["train", "val", "test"].index(split)
    for r in range(n):
        sim = AttackSimulator(cfg["attacks"], cfg["data"]["variables"], freq,
                              seed=cfg["project"]["seed"] + 100 * (k + 1) + 1000 * r)
        attacked, _ = sim.inject(clean, split, cfg["attacks"]["events_per_scenario"][split])
        yield r, wctx.transform(fb.transform(attacked))


def v2_metrics(model, F, cols) -> dict:
    y, g = F["label"].to_numpy(), F["sensor_id"].to_numpy()
    s = model.anomaly_score(F[cols], g)
    m = binary_metrics(y, s, (s >= model.threshold).astype(int))
    return {k: m[k] for k in ("precision", "recall", "f1", "pr_auc", "fpr")} | {
        "false_alarms_per_sensor_day": m["fp"] / (len(F) / STEPS_PER_DAY)}


def coordinated_metrics(model, F, events, cols, freq) -> dict:
    pred = (model.anomaly_score(F[cols], F["sensor_id"].to_numpy()) >= model.threshold).astype(int)
    tab = event_table(F, pred, events, freq)
    tgt = tab[tab["role"] == "target"]
    rows = F["event_id"].isin(tgt["event_id"]).to_numpy()
    return {"point_recall": float(pred[rows].mean()), "sustained_recall": float(tgt["sustained"].mean()),
            "events": int(len(tgt))}


def fit_quality(wctx, frames: dict, variables) -> pd.DataFrame:
    """How much of the greenhouse-wide level (median of all sensors) the weather explains, per split."""
    rows = []
    for split, F in frames.items():
        for v in variables:
            obs = dew_point(F["temperature"], F["humidity"]) if v == "dewpoint" else F[v]
            d = pd.DataFrame({"timestamp": F["timestamp"], "obs": obs.to_numpy(float),
                              "exp": wctx.expected(F, v)})
            med = d.groupby("timestamp")[["obs", "exp"]].median()
            res = med["obs"] - med["exp"]
            rows.append({"split": split, "variable": v, "r2_greenhouse_median": 1 - res.var() / med["obs"].var(),
                         "residual_std": res.std(), "per_sensor_r2_train": wctx.fit_r2_[v]})
    return pd.DataFrame(rows)


def reference_precision(fb, wctx) -> pd.DataFrame:
    """Typical error of each reference: robust spread (1.4826 x MAD) of the raw residual, per sensor and 3-hour
    slot, median over sensors and slots. Neighbours = virtual sensor (v2); weather = this script."""
    rows = []
    for v in wctx.variables:
        nb = float(np.median([np.median(m) for m in fb.nb_stats_[v]["r"][1].values()]))
        wr = float(np.median([np.median([s[1] for s in st.values()]) for st in wctx.stats_[v].values()]))
        rows.append({"variable": v, "neighbours_spread": nb, "weather_spread": wr, "ratio": wr / nb})
    return pd.DataFrame(rows)


def figure(wctx, F, w, path, days=7):
    t0 = F["timestamp"].min().normalize() + pd.Timedelta(days=1)
    F = F[(F["timestamp"] >= t0) & (F["timestamp"] < t0 + pd.Timedelta(days=days))]
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, v, unit in [(axes[0], "temperature", "°C"), (axes[1], "humidity", "%RH")]:
        d = pd.DataFrame({"timestamp": F["timestamp"], "obs": F[v].to_numpy(float), "exp": wctx.expected(F, v)})
        med = d.groupby("timestamp")[["obs", "exp"]].median()
        ax.plot(med.index, med["obs"], color="#2a78d6", lw=1.6, label="greenhouse (median of all sensors)")
        ax.plot(med.index, med["exp"], color="#eb6834", lw=1.6, label="predicted from the outside weather")
        out = w["t_out"] if v == "temperature" else w["rh_out"]
        out = out[(out.index >= med.index.min()) & (out.index <= med.index.max())]
        ax.plot(out.index, out, color="#52514e", lw=1, ls="--", label="outside (Open-Meteo)")
        ax.set_ylabel(unit)
        ax.set_title(f"{v.capitalize()}: one validation week", fontsize=10, loc="left")
        ax.grid(color="#e6e5e0", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.01, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--placements", type=int, default=5, help="placements of the v2 attacks in validation")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = resolve_path(cfg, "reports") / "weather"
    out.mkdir(parents=True, exist_ok=True)
    proc, feat, mdir = resolve_path(cfg, "processed"), resolve_path(cfg, "features"), resolve_path(cfg, "models")
    freq = _meta(cfg)["freq"]
    names = _feature_names(cfg)
    compact = model_columns(cfg, names, "unsupervised")
    s1, _ = load_models(cfg)
    fb = joblib.load(mdir / "feature_builder.joblib")
    w = read_weather(weather_file(cfg))

    # 1. clock offset, chosen on train
    train = pd.read_parquet(proc / "train.parquet")
    lag, lag_tab = best_lag(train.groupby("timestamp")["temperature"].median(), w)
    lag_tab.rename_axis("lag_hours").reset_index().to_csv(out / "weather_lag.csv", index=False)
    log.info("clock offset chosen on train: %+d h (correlation by lag: %s)", lag, lag_tab.round(3).to_dict())
    wctx = WeatherContext(w, lag_hours=lag, hour_bucket=cfg["features"]["neighbours"].get("hour_bucket", 3)).fit(train)
    W = wctx.feature_names

    frames = {k: wctx.transform(pd.read_parquet(feat / f"{k}.parquet"))
              for k in ("train_clean", "train_attacked", "val_attacked", "test_attacked")}
    fit = fit_quality(wctx, {"train": frames["train_clean"], "val": frames["val_attacked"][lambda d: d["label"] == 0],
                             "test": frames["test_attacked"][lambda d: d["label"] == 0]}, wctx.variables)
    fit.round(4).to_csv(out / "weather_fit.csv", index=False)
    prec = reference_precision(fb, wctx)
    prec.round(4).to_csv(out / "weather_reference_precision.csv", index=False)
    log.info("weather fit:\n%s\nreference precision:\n%s", fit.round(3).to_string(index=False),
             prec.round(3).to_string(index=False))
    figure(wctx, frames["val_attacked"][lambda d: d["label"] == 0], w, out / "weather_fit.png")

    # 2. models with the weather features (same settings), thresholds on the v2 validation attacks
    va, te = frames["val_attacked"], frames["test_attacked"]
    thr = cfg["models"]["threshold"]
    seed = cfg["project"]["seed"]
    p_if = {k: v for k, v in cfg["models"]["stage1"]["isolation_forest"].items() if k != "enabled"}
    p_xgb = {k: v for k, v in cfg["models"]["stage1"]["xgboost"].items() if k != "enabled"}
    m_if = IsolationForestDetector(seed=seed, **p_if)
    m_if.fit(frames["train_clean"][compact + W])
    m_xgb = XGBoostDetector(seed=seed, **p_xgb)
    ta = frames["train_attacked"]
    m_xgb.fit(ta[names + W], ta["label"].to_numpy(), ta["sensor_id"].to_numpy())
    cols = names + W
    for m in (m_if, m_xgb):
        s = m.anomaly_score(va[cols], va["sensor_id"].to_numpy())
        m.threshold = choose_threshold(s, va["label"].to_numpy(), thr["strategy"], thr["target_fpr"])
    variants = {"isolation_forest": s1["isolation_forest"], "isolation_forest+weather": m_if,
                "xgboost": s1["xgboost"], "xgboost+weather": m_xgb}

    v2_rows, co_rows = [], []
    for split, F in (("val", va), ("test", te)):
        for name, m in variants.items():
            v2_rows.append({"split": split, "model": name, **v2_metrics(m, F, cols)})
        for level, Fc, ev in coordinated_frames(cfg, fb, wctx, split, freq):
            for name, m in variants.items():
                co_rows.append({"split": split, "compromised_neighbours": level, "model": name,
                                **coordinated_metrics(m, Fc, ev, cols, freq)})
        log.info("%s done", split)
    v2 = pd.DataFrame(v2_rows)
    co = pd.DataFrame(co_rows)
    pl_rows = []
    for r, F in v2_placements(cfg, fb, wctx, "val", freq, args.placements):
        for name, m in variants.items():
            pl_rows.append({"placement": r, "model": name, **v2_metrics(m, F, cols)})
    pl = pd.DataFrame(pl_rows)
    pl.round(4).to_csv(out / "weather_val_placements.csv", index=False)
    v2.round(4).to_csv(out / "weather_v2.csv", index=False)
    co.round(4).to_csv(out / "weather_coordinated.csv", index=False)

    # 3. decision on validation only
    dec = []
    for base in ("isolation_forest", "xgboost"):
        new = f"{base}+weather"
        b = pl[pl["model"] == base].set_index("placement")
        n = pl[pl["model"] == new].set_index("placement")
        cv = co[(co["split"] == "val") & (co["compromised_neighbours"] >= 3)].groupby("model")["point_recall"].mean()
        gains = n["f1"] - b["f1"]
        gain_f1, gain_co = float(gains.mean()), cv[new] - cv[base]
        wins = int((gains > 0).sum())
        more_alarms = n["false_alarms_per_sensor_day"].mean() > b["false_alarms_per_sensor_day"].mean() * 1.05
        f1_ok = gain_f1 >= 0.005 and wins >= len(gains) - 1
        keep = (f1_ok or gain_co >= 0.05) and not more_alarms and gain_f1 >= -0.005
        dec.append({"model": base, "val_f1_mean": b["f1"].mean(), "with_weather": n["f1"].mean(),
                    "f1_gain_mean": gain_f1, "f1_gain_min": gains.min(), "f1_gain_max": gains.max(),
                    "placements_improved": f"{wins}/{len(gains)}",
                    "val_false_alarms_per_sensor_day": b["false_alarms_per_sensor_day"].mean(),
                    "with_weather_false_alarms": n["false_alarms_per_sensor_day"].mean(),
                    "val_coordinated_3_4_point_recall": cv[base], "with_weather_coordinated": cv[new],
                    "keep_weather": bool(keep)})
    dec = pd.DataFrame(dec)
    dec.round(4).to_csv(out / "weather_decision.csv", index=False)

    piv = co.pivot_table(index=["split", "model"], columns="compromised_neighbours", values="point_recall")
    sus = co.pivot_table(index=["split", "model"], columns="compromised_neighbours", values="sustained_recall")
    lines = ["# Outside weather as a context reference (Greenhouse-1)", "",
             f"Clock offset chosen on train: {lag:+d} h (sensor timestamps behave like UTC if 0).", "",
             "## How much the weather explains", "", fit.round(3).to_markdown(index=False), "",
             "## How precise each reference is (typical error per sensor and 3-hour slot, in the variable's unit)", "",
             prec.round(3).to_markdown(index=False), "",
             "## Ordinary (v2) attacks", "", v2.round(3).to_markdown(index=False), "",
             f"## Ordinary (v2) attacks, {args.placements} placements in the validation period", "",
             pl.pivot_table(index="placement", columns="model", values="f1").round(3).to_markdown(), "",
             "## Coordinated offset: share of the target's attacked readings flagged", "",
             piv.round(2).to_markdown(), "",
             "## Coordinated offset: sustained detection of the target (>= 3 consecutive alerts)", "",
             sus.round(2).to_markdown(), "",
             "## Decision (validation only)", "", dec.round(3).to_markdown(index=False), ""]
    (out / "weather_summary.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("\n%s", v2.round(3).to_string(index=False))
    log.info("\n%s", piv.round(2).to_string())
    log.info("\n%s", dec.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
