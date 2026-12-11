"""Phase 3, step 1: stress tests - harder attacks scored by the FROZEN v2 models (no retraining).

For each stress scenario of config.yaml > stress and each difficulty level, the attacks are injected into the
clean validation and test periods (one scenario and one level at a time), the v2 feature builder turns them into
features, and every saved stage-1 model scores them with its validation threshold.

Three candidate fixes are fitted here and judged on VALIDATION (v2 attacks and stress attacks), never on test:
    isolation_forest+radio    Isolation Forest, compact features + radio features (rssi_dev, snr_dev)
    isolation_forest+global   Isolation Forest, compact features + greenhouse-wide gaps (xdev, xdev_mean: the
                              distance to the median of ALL sensors, which a few colluding neighbours cannot move)
    radio_rule                alert when the signal strength or SNR jumps (|deviation| / normal spread), threshold
                              set for 0.5 % false alarms on the v2 validation period
    isolation_forest|zscore   second line of defence: alert when Isolation Forest OR the z-score rule (which
                              compares each sensor with the median of ALL sensors) alerts. The z-score threshold
                              is chosen on validation: best recall on the coordinated stress attacks, while the
                              F1 on the v2 validation attacks stays within 0.01 of Isolation Forest alone.

Each event is also checked on the CLEAN data over the same rows ("chance" columns): with about 1-2 % false
alarms, a long event often contains one alert by pure chance. "sustained" = at least 3 consecutive alerts.

Writes to reports/stress/:
    stress_events.csv               one row per attacked sensor and model (detected, delay, ...)
    stress_results.csv              one row per split, scenario, level and model
    variants_validation.csv         the candidate fixes against Isolation Forest on the v2 validation attacks
    second_line_validation.csv      how the z-score threshold of the second line was chosen
    fixes_on_v2_test.csv            the cost of the fixes on the ordinary v2 test attacks (F1, false alarms)
    stress_*.png                    the curves used in the report
Needs the v2 pipeline to have run first (models/, data/processed/, data/features/).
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

from agri_anomaly.config import load_config, resolve_path  # noqa: E402
from agri_anomaly.evaluate import binary_metrics, choose_threshold  # noqa: E402
from agri_anomaly.models.classical import IsolationForestDetector  # noqa: E402
from agri_anomaly.pipeline import _feature_names, _meta, load_models, model_columns  # noqa: E402
from agri_anomaly.stress import StressSimulator, event_table  # noqa: E402
from agri_anomaly.utils import get_logger  # noqa: E402

log = get_logger("stress")
RADIO = ["rssi_dev", "snr_dev"]
COLORS = {"xgboost": "#1f77b4", "random_forest": "#aec7e8", "isolation_forest": "#d62728",
          "isolation_forest+global": "#ff7f0e", "isolation_forest+radio": "#ff9896", "radio_rule": "#8c564b",
          "isolation_forest|zscore": "#17becf", "one_class_svm": "#2ca02c", "zscore_baseline": "#7f7f7f",
          "autoencoder": "#9467bd"}
MAIN = ["xgboost", "random_forest", "isolation_forest", "isolation_forest|zscore", "one_class_svm",
        "autoencoder", "zscore_baseline"]
LEVEL_NAMES = {"coordinated_offset": "compromised neighbours (out of 5)",
               "dewpoint_preserving": "temperature shift (x sensor std)",
               "temperature_offset": "temperature shift (x sensor std)",
               "radio_spoofing": "RSSI jump (dB)", "stealthy_drift": "final drift (x sensor std)"}


class RadioRule:
    """Alert when the radio signal jumps: max(|rssi_dev|, |snr_dev|) in units of their normal spread."""
    name, kind, trained_on = "radio_rule", "rule", "normal spread only"

    def __init__(self, cols: list[str]):
        self.cols, self.scale, self.threshold, self.val_f1, self.feature_names = cols, {}, None, None, cols

    def fit(self, X: pd.DataFrame) -> "RadioRule":
        for c in self.cols:
            x = X[c].to_numpy(float)
            self.scale[c] = max(1.4826 * float(np.median(np.abs(x - np.median(x)))), 1e-3)
        return self

    def anomaly_score(self, X: pd.DataFrame, groups=None) -> np.ndarray:
        return np.max(np.vstack([np.abs(X[c].to_numpy(float)) / self.scale[c] for c in self.cols]), axis=0)


class EitherDetector:
    """Alert when the main detector alerts OR the second one passes its own (stricter) threshold."""
    kind, trained_on = "unsupervised", "normal data"

    def __init__(self, name: str, first, second, second_threshold: float):
        self.name, self.first, self.second, self.second_threshold = name, first, second, second_threshold
        self.threshold, self.val_f1 = 0.5, None
        self.feature_names = list(dict.fromkeys(list(first.feature_names or []) + list(second.feature_names or [])))

    def anomaly_score(self, X: pd.DataFrame, groups=None) -> np.ndarray:
        a = self.first.anomaly_score(X, groups) >= self.first.threshold
        b = self.second.anomaly_score(X, groups) >= self.second_threshold
        return (a | b).astype(float)


def stress_frame(cfg, fb, clean, si, ci, scen, spec, li, level, freq):
    """The stress frame of one split, scenario and level (same seed wherever it is rebuilt)."""
    seed = cfg["project"]["seed"] + 10_000 * (si + 1) + 100 * ci + li
    sim = StressSimulator(cfg["stress"], cfg["data"]["variables"], freq, fb.nb_, seed=seed)
    frame, events = sim.inject(clean, cfg["stress"]["splits"][si], scen, level, cfg["stress"]["events_per_level"])
    return fb.transform(frame), events


def second_line(cfg, names, s1, fb, freq, out) -> EitherDetector:
    """Choose the z-score threshold of the second line on VALIDATION only."""
    feat, proc = resolve_path(cfg, "features"), resolve_path(cfg, "processed")
    va = pd.read_parquet(feat / "val_attacked.parquet")
    y, g = va["label"].to_numpy(), va["sensor_id"].to_numpy()
    iso, z = s1["isolation_forest"], s1["zscore_baseline"]
    a_va = iso.anomaly_score(va[names], g) >= iso.threshold
    z_va = z.anomaly_score(va[names], g)
    base_f1 = binary_metrics(y, a_va.astype(float), a_va.astype(int))["f1"]
    si = cfg["stress"]["splits"].index("val")
    clean = pd.read_parquet(proc / "val.parquet")
    scen = "coordinated_offset"
    ci = list(cfg["stress"]["scenarios"]).index(scen)
    spec = cfg["stress"]["scenarios"][scen]
    frames = [stress_frame(cfg, fb, clean, si, ci, scen, spec, li, lv, freq)[0]
              for li, lv in enumerate(spec["levels"]) if lv >= 3]
    rows = []
    for q in (0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02):
        thr = np.inf if q == 0 else float(np.quantile(z_va[y == 0], 1 - q))
        comb = a_va | (z_va >= thr)
        m = binary_metrics(y, comb.astype(float), comb.astype(int))
        rec = [float(((iso.anomaly_score(F[names], F["sensor_id"].to_numpy()) >= iso.threshold) |
                      (z.anomaly_score(F[names], F["sensor_id"].to_numpy()) >= thr))[F["label"].to_numpy() == 1].mean())
               for F in frames]
        rows.append({"zscore_extra_fpr_target": q, "zscore_threshold": thr, "v2_val_f1": m["f1"], "v2_val_fpr": m["fpr"],
                     "coordinated_3_4_point_recall": float(np.mean(rec))})
    tab = pd.DataFrame(rows)
    ok = tab[tab["v2_val_f1"] >= base_f1 - 0.01]
    best = ok.loc[ok["coordinated_3_4_point_recall"].idxmax()]
    tab["chosen"] = tab.index == best.name
    tab.round(4).to_csv(out / "second_line_validation.csv", index=False)
    log.info("second line (z-score threshold chosen on validation):\n%s", tab.round(3).to_string(index=False))
    return EitherDetector("isolation_forest|zscore", iso, z, float(best["zscore_threshold"]))


def variants(cfg: dict, names: list[str], s1: dict, out: Path) -> dict:
    """Candidate fixes, fitted on clean train, thresholds chosen on the v2 validation attacks."""
    feat = resolve_path(cfg, "features")
    tc = pd.read_parquet(feat / "train_clean.parquet")
    va = pd.read_parquet(feat / "val_attacked.parquet")
    y, g = va["label"].to_numpy(), va["sensor_id"].to_numpy()
    compact = model_columns(cfg, names, "unsupervised")
    params = {k: v for k, v in cfg["models"]["stage1"]["isolation_forest"].items() if k != "enabled"}
    thr = cfg["models"]["threshold"]
    extra = {"isolation_forest+radio": [c for c in RADIO if c in names],
             "isolation_forest+global": [c for c in names if c.endswith(("_xdev", "_xdev_mean"))]}
    found = {}
    for name, cols in extra.items():
        if not cols:
            continue
        m = IsolationForestDetector(seed=cfg["project"]["seed"], **params)
        m.name = name
        m.fit(tc[compact + cols])
        m.threshold = choose_threshold(m.anomaly_score(va[names], g), y, thr["strategy"], thr["target_fpr"])
        found[name] = m
    radio = [c for c in RADIO if c in names]
    if radio:
        r = RadioRule(radio).fit(tc)
        r.threshold = choose_threshold(r.anomaly_score(va), y, "fpr", 0.005)
        found["radio_rule"] = r
    rows = []
    for name, model in {"isolation_forest": s1["isolation_forest"], **found}.items():
        sc = model.anomaly_score(va[names], g)
        m = binary_metrics(y, sc, (sc >= model.threshold).astype(int))
        model.val_f1 = m["f1"]
        rows.append({"model": name, "features": len(model.feature_names or []), **m})
    tab = pd.DataFrame(rows).round(4)
    tab.to_csv(out / "variants_validation.csv", index=False)
    log.info("candidate fixes on the v2 validation attacks:\n%s",
             tab[["model", "features", "f1", "pr_auc", "fpr"]].round(3).to_string(index=False))
    return found


def summarise(F, pred, tab, split, scenario, level, model, kind, type_ok, days) -> dict:
    normal = F["label"].to_numpy() == 0
    tgt = tab[tab["role"] == "target"]
    acc = tab[tab["role"] == "accomplice"]
    tgt_rows = F["event_id"].isin(tgt["event_id"]).to_numpy()
    flagged_tgt = tgt_rows & (pred == 1)
    return {"split": split, "scenario": scenario, "level": level, "model": model, "kind": kind,
            "events": int(len(tgt)),
            "event_recall": float(tgt["detected"].mean()) if len(tgt) else np.nan,
            "chance_event_recall": float(tgt["chance_detected"].mean()) if len(tgt) else np.nan,
            "sustained_recall": float(tgt["sustained"].mean()) if len(tgt) else np.nan,
            "chance_sustained_recall": float(tgt["chance_sustained"].mean()) if len(tgt) else np.nan,
            "point_recall": float(pred[tgt_rows].mean()) if tgt_rows.any() else np.nan,
            "mean_delay_min": float(tgt["delay_min"].mean()) if tgt["delay_min"].notna().any() else np.nan,
            "sustained_delay_min": (float(tgt["sustained_delay_min"].mean())
                                    if tgt["sustained_delay_min"].notna().any() else np.nan),
            "accomplice_sustained_recall": float(acc["sustained"].mean()) if len(acc) else np.nan,
            "type_correct_share": float(type_ok[flagged_tgt].mean()) if flagged_tgt.any() else np.nan,
            "fpr": float(pred[normal].mean()),
            "false_alarms_per_day": float(pred[normal].sum() / days)}


def plot_curves(res: pd.DataFrame, out: Path) -> None:
    te = res[res["split"] == "test"]
    radio = MAIN + ["isolation_forest+radio", "radio_rule"]
    panels = [("coordinated_offset", "point_recall", "Coordinated offset: target readings flagged", MAIN),
              ("stealthy_drift", "point_recall", "Stealthy drift: readings flagged", MAIN),
              ("stealthy_drift", "sustained_delay_min", "Stealthy drift: hours until 3 alerts in a row", MAIN),
              ("radio_spoofing", "point_recall", "Radio spoofing: readings flagged", radio)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, (scen, col, title, keep) in zip(axes.ravel(), panels):
        sub = te[(te["scenario"] == scen) & te["model"].isin(keep)]
        for model in [m for m in keep if m in set(sub["model"])]:
            g = sub[sub["model"] == model].sort_values("level")
            yv = g[col] / 60 if col == "sustained_delay_min" else g[col]
            ax.plot(g["level"], yv, marker="o", lw=1.5, ms=5, color=COLORS.get(model), label=model)
        ylabel = "hours" if col == "sustained_delay_min" else "share of attacked readings flagged"
        ax.set(title=title, xlabel=LEVEL_NAMES[scen], ylabel=ylabel)
        if col != "sustained_delay_min":
            ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="lower left")
    axes[1, 1].legend(fontsize=8, loc="lower left")
    fig.suptitle("Stress tests on the test period (frozen v2 models, 12 events per level)")
    fig.tight_layout()
    fig.savefig(out / "stress_curves.png", dpi=150)
    plt.close(fig)

    sub = te[te["scenario"].isin(["dewpoint_preserving", "temperature_offset"])]
    models = [m for m in MAIN if m in set(sub["model"])]
    levels = sorted(sub["level"].unique())
    fig, axes = plt.subplots(1, len(levels), figsize=(4.2 * len(levels), 4.2), sharey=True)
    for ax, lv in zip(np.atleast_1d(axes), levels):
        g = sub[sub["level"] == lv].set_index(["model", "scenario"])["point_recall"]
        x = np.arange(len(models))
        for k, (scen, lab) in enumerate((("temperature_offset", "temperature only"),
                                          ("dewpoint_preserving", "dew point preserved"))):
            vals = [g.get((m, scen), np.nan) for m in models]
            ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, label=lab, color=["#bbbbbb", "#00798c"][k])
        ax.set_xticks(x, models, rotation=35, ha="right", fontsize=8)
        ax.set(title=f"shift = {lv} x std", ylim=(0, 1.05))
        ax.grid(alpha=0.3, axis="y")
    np.atleast_1d(axes)[0].set_ylabel("share of attacked readings flagged")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle("Physics-aware attacker: temperature offset with and without keeping the dew point (test)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "stress_dewpoint.png", dpi=150)
    plt.close(fig)


def main(cfg: dict) -> pd.DataFrame:
    meta = _meta(cfg)
    freq = meta["freq"]
    proc, mdir = resolve_path(cfg, "processed"), resolve_path(cfg, "models")
    out = resolve_path(cfg, "reports") / "stress"
    out.mkdir(parents=True, exist_ok=True)
    fb = joblib.load(mdir / "feature_builder.joblib")
    names = _feature_names(cfg)
    s1, s2 = load_models(cfg)
    best2 = max(s2, key=lambda k: getattr(s2[k], "val_macro_f1", 0))
    models = dict(s1)
    models.update(variants(cfg, names, s1, out))
    models["isolation_forest|zscore"] = second_line(cfg, names, s1, fb, freq, out)

    scfg = cfg["stress"]
    ev_rows, rows = [], []
    for si, split in enumerate(scfg["splits"]):
        clean = pd.read_parquet(proc / f"{split}.parquet")
        Fc = fb.transform(clean.assign(label=0, category="normal", scenario="normal", event_id=-1))
        pred_clean = {m: (model.anomaly_score(Fc[names], Fc["sensor_id"].to_numpy()) >= model.threshold).astype(int)
                      for m, model in models.items()}
        for ci, (scen, spec) in enumerate(scfg["scenarios"].items()):
            for li, level in enumerate(spec["levels"]):
                F, events = stress_frame(cfg, fb, clean, si, ci, scen, spec, li, level, freq)
                assert (F["timestamp"].to_numpy() == Fc["timestamp"].to_numpy()).all() and \
                    (F["sensor_id"].to_numpy() == Fc["sensor_id"].to_numpy()).all()
                X, grp = F[names], F["sensor_id"].to_numpy()
                days = (F["timestamp"].max() - F["timestamp"].min()) / pd.Timedelta("1D")
                type_ok = s2[best2].predict(X) == spec["category"]
                for mname, model in models.items():
                    pred = (model.anomaly_score(X, grp) >= model.threshold).astype(int)
                    tab = event_table(F, pred, events, freq, pred_clean[mname])
                    tab.insert(0, "model", mname)
                    ev_rows.append(tab)
                    rows.append(summarise(F, pred, tab, split, scen, level, mname, model.kind, type_ok, days))
                done = pd.DataFrame(rows[-len(models):])
                log.info("[%s] %-20s level %-5s %2d events | point recall: %s", split, scen, level,
                         len(events[events["role"] == "target"]),
                         ", ".join(f"{m}={r:.2f}" for m, r in zip(done["model"], done["point_recall"])))
    res = pd.DataFrame(rows)
    res.to_csv(out / "stress_results.csv", index=False)
    te_v2 = pd.read_parquet(resolve_path(cfg, "features") / "test_attacked.parquet")
    y, g = te_v2["label"].to_numpy(), te_v2["sensor_id"].to_numpy()
    days = (te_v2["timestamp"].max() - te_v2["timestamp"].min()) / pd.Timedelta("1D")
    cost = []
    for mname in ("isolation_forest", "isolation_forest|zscore", "isolation_forest+radio", "isolation_forest+global"):
        if mname in models:
            sc = models[mname].anomaly_score(te_v2[names], g)
            p = (sc >= models[mname].threshold).astype(int)
            m = binary_metrics(y, sc, p)
            cost.append({"model": mname, "f1": m["f1"], "precision": m["precision"], "recall": m["recall"],
                         "fpr": m["fpr"], "false_alarms_per_day": m["fp"] / days})
    pd.DataFrame(cost).round(4).to_csv(out / "fixes_on_v2_test.csv", index=False)
    log.info("fixes on the v2 test attacks:\n%s", pd.DataFrame(cost).round(3).to_string(index=False))
    pd.concat(ev_rows, ignore_index=True).to_csv(out / "stress_events.csv", index=False)
    plot_curves(res, out)
    te = res[res["split"] == "test"]
    for col in ("point_recall", "sustained_recall", "chance_sustained_recall"):
        log.info("\n%s (test)\n%s", col.upper(), te.pivot_table(index=["scenario", "level"], columns="model",
                                                                 values=col).round(2).to_string())
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to config.yaml (default: project root)")
    args = ap.parse_args()
    main(load_config(args.config))
