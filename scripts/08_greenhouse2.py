"""Phase 3, step 2: does the method carry over to a second greenhouse?

Greenhouse-2 (Zenodo 5793685): 19 sensors AF49-AF67, another tomato greenhouse, in the Netherlands, autumn 2020.
Study window and attack density: config_greenhouse2.yaml (everything else is config.yaml).

Experiment A  same method, refitted: the whole pipeline (01-05) runs again on Greenhouse-2 with the SAME
              settings (features, models, hyper-parameters, nothing re-tuned). Models are retrained and the
              thresholds re-chosen on Greenhouse-2's own validation period, exactly as was done for Greenhouse-1.
Experiment B  transfer: the Greenhouse-1 models are reused WITHOUT any retraining. Only the part that needs no
              labels is refitted on Greenhouse-2's clean training data: the feature builder (which sensors are
              neighbours of which, the normal spread of each sensor per time slot). Two variants:
                B1 frozen        Greenhouse-1 thresholds kept as they are ("plug and play")
                B2 recalibrated  thresholds re-chosen on Greenhouse-2's validation period (needs simulated
                                 attacks there, but no training)

Evaluation: the test period of each greenhouse, with R different placements of the simulated attacks (the first
one is the placement used by 05_evaluate.py) and the same attack density per sensor-day in both greenhouses.
Greenhouse-1 is scored the same way with its own models, as the reference.

Writes reports/greenhouse2/:
    transfer_runs.csv           one row per setup, model and placement
    transfer_summary.csv        mean, min and max over the placements
    transfer_per_scenario.csv   event recall per scenario (all placements pooled)
    transfer_stage2.csv         stage 2 (outlier / fault / falsification) macro F1 on the true anomalies
    transfer_thresholds.csv     Greenhouse-1 thresholds against the ones re-chosen on Greenhouse-2 (B2)
    transfer_per_sensor.csv     per Greenhouse-2 sensor: how closely it follows the greenhouse median, its
                                virtual-sensor neighbours, false alarms per day and recall (A and B2)
    greenhouse_comparison.md    the tables used in the report
    figures/transfer_f1_false_alarms.png
Runs the Greenhouse-2 pipeline first (experiment A) unless --skip-pipeline. Needs the Greenhouse-1 (v2) pipeline
to have run (models/, data/processed/).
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
from agri_anomaly.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from agri_anomaly.evaluate import binary_metrics, choose_threshold, per_scenario, stage2_report  # noqa: E402
from agri_anomaly.pipeline import _feature_names, _meta, load_models, run_all  # noqa: E402
from agri_anomaly.utils import get_logger  # noqa: E402

log = get_logger("greenhouse2")
MODELS = ["xgboost", "random_forest", "isolation_forest", "one_class_svm", "autoencoder", "zscore_baseline"]
REF, A, B1, B2 = "G1 reference", "G2 A: refitted", "G2 B1: G1 models, G1 thresholds", "G2 B2: G1 models, new thresholds"
SETUPS = [REF, A, B1, B2]
COLORS = dict(zip(SETUPS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))   # validated categorical slots 1-4
STEPS_PER_DAY = 288                                                       # 5-minute grid


def test_placements(cfg: dict, builder, n_placements: int):
    """Attacks injected R times into the clean test period. Placement 0 = the one of 05_evaluate.py."""
    meta, proc = _meta(cfg), resolve_path(cfg, "processed")
    clean = pd.read_parquet(proc / "test.parquet")
    n = cfg["attacks"]["events_per_scenario"]["test"]
    for r in range(n_placements):
        sim = AttackSimulator(cfg["attacks"], cfg["data"]["variables"], meta["freq"],
                              seed=cfg["project"]["seed"] + 300 + 1000 * r)
        attacked, _ = sim.inject(clean, "test", n)
        yield r, builder.transform(attacked)


def score_setup(setup: str, F: pd.DataFrame, names: list[str], s1: dict, thresholds: dict) -> tuple[list, dict]:
    X, y, g = F[names], F["label"].to_numpy(), F["sensor_id"].to_numpy()
    sensor_days = len(F) / STEPS_PER_DAY
    rows, preds = [], {}
    for name in MODELS:
        if name not in s1:
            continue
        s = s1[name].anomaly_score(X, g)
        p = (s >= thresholds[name]).astype(int)
        m = binary_metrics(y, s, p)
        ev = per_scenario(F, p)
        preds[name] = p
        rows.append({"setup": setup, "model": name, "anomalous_%": round(100 * y.mean(), 2),
                     **{k: m[k] for k in ("precision", "recall", "f1", "roc_auc", "pr_auc", "fpr", "tp", "fp", "fn")},
                     "false_alarms_per_sensor_day": m["fp"] / sensor_days,
                     "event_recall": float((ev["event_recall"] * ev["events"]).sum() / ev["events"].sum()),
                     "threshold": thresholds[name]})
    return rows, preds


def per_sensor_counts(setup: str, F: pd.DataFrame, preds: dict, r: int) -> list:
    rows = []
    d = F[["sensor_id", "label"]].copy()
    for m in ("isolation_forest", "xgboost", "zscore_baseline"):
        if m not in preds:
            continue
        d["p"] = preds[m]
        g = d.groupby("sensor_id")
        rows.append(pd.DataFrame({"setup": setup, "model": m, "placement": r, "rows": g.size(),
                                  "normal": g["label"].apply(lambda x: int((x == 0).sum())),
                                  "fp": g.apply(lambda x: int(((x["label"] == 0) & (x["p"] == 1)).sum())),
                                  "attacked": g["label"].sum(),
                                  "tp": g.apply(lambda x: int(((x["label"] == 1) & (x["p"] == 1)).sum()))
                                  }).reset_index())
    return rows


def climate_zones(cfg: dict) -> pd.DataFrame:
    """How closely each sensor follows the greenhouse median (clean training period)."""
    x = pd.read_parquet(resolve_path(cfg, "processed") / "train.parquet")
    out = {}
    for v in cfg["data"]["variables"]:
        p = x.pivot_table(index="timestamp", columns="sensor_id", values=v)
        med = p.median(axis=1)
        out[f"{v}_corr_with_median"] = p.corrwith(med)
        out[f"{v}_mean_gap_to_median"] = p.sub(med, axis=0).mean()
    return pd.DataFrame(out)


def stage2_macro(F: pd.DataFrame, names: list[str], s2: dict) -> tuple[str, float]:
    best = max(s2, key=lambda k: getattr(s2[k], "val_macro_f1", 0))
    anom = F[F["label"] == 1]
    table, _ = stage2_report(anom["category"].to_numpy(), s2[best].predict(anom[names]))
    return best, float(table.loc["macro avg", "f1-score"])


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    cols = ["anomalous_%", "precision", "recall", "f1", "pr_auc", "roc_auc", "false_alarms_per_sensor_day",
            "event_recall"]
    agg = runs.groupby(["setup", "model"])[cols].agg(["mean", "min", "max"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg = agg.reset_index()
    agg["setup"] = pd.Categorical(agg["setup"], SETUPS, ordered=True)
    agg["model"] = pd.Categorical(agg["model"], MODELS, ordered=True)
    return agg.sort_values(["model", "setup"]).reset_index(drop=True)


def figure(summary: pd.DataFrame, path: Path) -> None:
    models = [m for m in MODELS if m in set(summary["model"].astype(str))]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    h = 0.8 / len(SETUPS)
    y0 = np.arange(len(models))
    for ax, metric, title, fmt in [(axes[0], "f1", "F1 on the test period (higher is better)", "{:.2f}"),
                                   (axes[1], "false_alarms_per_sensor_day",
                                    "False alarms per sensor per day (lower is better)", "{:.1f}")]:
        for k, setup in enumerate(SETUPS):
            d = summary[summary["setup"] == setup].set_index("model").reindex(models)
            mean = d[f"{metric}_mean"].to_numpy(float)
            err = np.vstack([mean - d[f"{metric}_min"].to_numpy(float), d[f"{metric}_max"].to_numpy(float) - mean])
            yy = y0 + (k - (len(SETUPS) - 1) / 2) * h
            ax.barh(yy, mean, height=h * 0.9, color=COLORS[setup], label=setup, edgecolor="white", linewidth=1)
            ax.errorbar(mean, yy, xerr=err, fmt="none", ecolor="#52514e", elinewidth=0.8, capsize=2)
            for yi, v, hi in zip(yy, mean, d[f"{metric}_max"].to_numpy(float)):
                if np.isfinite(v):
                    ax.text(hi + (0.01 if metric == "f1" else 0.4), yi, fmt.format(v), va="center", fontsize=7,
                            color="#0b0b0b")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="x", color="#e6e5e0", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_xlim(0, 1.08)
    axes[0].set_yticks(y0, models)
    axes[0].invert_yaxis()
    axes[1].set_xlim(0, axes[1].get_xlim()[1] * 1.08)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.94), ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Greenhouse-1 reference vs Greenhouse-2 (mean over attack placements, error bars = min-max)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fmt_range(row, col, nd=2) -> str:
    return f"{row[f'{col}_mean']:.{nd}f} ({row[f'{col}_min']:.{nd}f}-{row[f'{col}_max']:.{nd}f})"


def sensor_section(per_sensor: pd.DataFrame) -> list:
    cols = ["temperature_neighbours", "temperature_corr_with_median", "humidity_corr_with_median",
            "humidity_mean_gap_to_median"]
    show = {}
    for m in ("isolation_forest", "xgboost", "zscore_baseline"):
        show[f"{m} false alarms/day (A)"] = per_sensor[f"{m} | {A} | false_alarms_per_day"]
        show[f"{m} recall (A)"] = per_sensor[f"{m} | {A} | recall"]
    t = per_sensor[cols].join(pd.DataFrame(show))
    t = t.sort_values("humidity_corr_with_median")
    return ["## Per sensor (Greenhouse-2, experiment A, all placements pooled)", "",
            "Sensors sorted by how closely their humidity follows the greenhouse median (clean training period).", "",
            t.round(2).to_markdown(), ""]


def markdown(summary, scen, st2, thr, audit, cfg2, n_placements, per_sensor) -> str:
    lines = ["# Greenhouse-2: does the method carry over?", "",
             f"Test period, {n_placements} placements of the simulated attacks, same attack density per sensor-day "
             f"in both greenhouses. Values: mean (min-max).", "",
             "## Data", "", audit, "",
             "## Detection (stage 1)", "",
             "| model | setup | anomalous % | precision | recall | F1 | PR-AUC | false alarms / sensor / day | "
             "event recall |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r['model']} | {r['setup']} | {r['anomalous_%_mean']:.1f} | {r['precision_mean']:.2f} | "
                     f"{r['recall_mean']:.2f} | {fmt_range(r, 'f1')} | {r['pr_auc_mean']:.2f} | "
                     f"{fmt_range(r, 'false_alarms_per_sensor_day', 1)} | {r['event_recall_mean']:.2f} |")
    lines += ["", "## Event recall per scenario (all placements pooled)", "", scen.round(2).to_markdown(), "",
              "## Stage 2: outlier / fault / falsification (macro F1 on the true anomalies)", "",
              st2.round(3).to_markdown(index=False), "",
              "## Thresholds: Greenhouse-1 against re-chosen on Greenhouse-2 validation (B2)", "",
              thr.round(4).to_markdown(index=False), ""] + sensor_section(per_sensor)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config1", default=None, help="Greenhouse-1 config (default: config.yaml)")
    ap.add_argument("--config2", default=str(PROJECT_ROOT / "config_greenhouse2.yaml"))
    ap.add_argument("--placements", type=int, default=5, help="attack placements on each test period")
    ap.add_argument("--skip-pipeline", action="store_true", help="reuse the Greenhouse-2 models already trained")
    args = ap.parse_args()
    cfg1, cfg2 = load_config(args.config1), load_config(args.config2)

    if not args.skip_pipeline or not (resolve_path(cfg2, "models") / "stage1").exists():
        log.info("Experiment A: whole pipeline on Greenhouse-2 (same settings, models retrained)")
        run_all(cfg2)

    names1, names2 = _feature_names(cfg1), _feature_names(cfg2)
    if names1 != names2:
        raise SystemExit(f"feature lists differ between the greenhouses: {set(names1) ^ set(names2)}")
    names = names1
    s1_g1, s2_g1 = load_models(cfg1)
    s1_g2, s2_g2 = load_models(cfg2)
    fb1 = joblib.load(resolve_path(cfg1, "models") / "feature_builder.joblib")
    fb2 = joblib.load(resolve_path(cfg2, "models") / "feature_builder.joblib")   # fitted on clean G2 train only
    rep = resolve_path(cfg2, "reports")
    (rep / "figures").mkdir(parents=True, exist_ok=True)

    # B2: Greenhouse-1 models, thresholds re-chosen on Greenhouse-2 validation (same rule: best F1)
    va = pd.read_parquet(resolve_path(cfg2, "features") / "val_attacked.parquet")
    strategy = cfg1["models"]["threshold"]
    thr_g1 = {m: s1_g1[m].threshold for m in s1_g1}
    thr_b2, thr_rows = {}, []
    for m in MODELS:
        if m not in s1_g1:
            continue
        s = s1_g1[m].anomaly_score(va[names], va["sensor_id"].to_numpy())
        thr_b2[m] = choose_threshold(s, va["label"].to_numpy(), strategy["strategy"], strategy["target_fpr"])
        thr_rows.append({"model": m, "G1 threshold": thr_g1[m], "G2 A threshold (G2 models)": s1_g2[m].threshold,
                         "B2 threshold (G1 models, chosen on G2 val)": thr_b2[m]})
    thr = pd.DataFrame(thr_rows)

    runs, scen_rows, st2_rows, sensor_rows = [], [], [], []
    for greenhouse, cfg, fb in [("G1", cfg1, fb1), ("G2", cfg2, fb2)]:
        for r, F in test_placements(cfg, fb, args.placements):
            setups = [(REF, s1_g1, thr_g1, s2_g1)] if greenhouse == "G1" else \
                     [(A, s1_g2, {m: s1_g2[m].threshold for m in s1_g2}, s2_g2), (B1, s1_g1, thr_g1, s2_g1),
                      (B2, s1_g1, thr_b2, s2_g1)]
            for setup, s1, thresholds, s2 in setups:
                rows, preds = score_setup(setup, F, names, s1, thresholds)
                for row in rows:
                    row["placement"] = r
                runs += rows
                for m in ("isolation_forest", "xgboost"):
                    sc = per_scenario(F, preds[m]).assign(setup=setup, model=m, placement=r)
                    scen_rows.append(sc)
                if setup in (A, B2):
                    sensor_rows += per_sensor_counts(setup, F, preds, r)
                if setup != B2:                    # stage 2 does not depend on the stage-1 threshold
                    clf, macro = stage2_macro(F, names, s2)
                    st2_rows.append({"setup": setup if setup != B1 else "G2 B: G1 classifier", "classifier": clf,
                                     "placement": r, "macro_f1": macro})
            log.info("%s placement %d done", greenhouse, r)

    runs = pd.DataFrame(runs)
    summary = summarise(runs)
    sc = pd.concat(scen_rows, ignore_index=True)
    sc["detected"] = sc["event_recall"] * sc["events"]
    pooled = sc.groupby(["model", "setup", "scenario"])[["detected", "events"]].sum()
    scen = (pooled["detected"] / pooled["events"]).unstack("scenario")
    order = [s for s in cfg1["attacks"]["scenarios"] if s in scen.columns]
    scen = scen[order].reindex(pd.MultiIndex.from_product([["isolation_forest", "xgboost"], SETUPS]))
    st2 = pd.DataFrame(st2_rows).groupby(["setup", "classifier"])["macro_f1"].agg(["mean", "min", "max"]).reset_index()

    ps = pd.concat(sensor_rows, ignore_index=True).groupby(["setup", "model", "sensor_id"])[
        ["rows", "normal", "fp", "attacked", "tp"]].sum()
    ps["false_alarms_per_day"] = ps["fp"] / (ps["normal"] / STEPS_PER_DAY)
    ps["recall"] = ps["tp"] / ps["attacked"].where(ps["attacked"] > 0)
    zones = climate_zones(cfg2)
    per_sensor = ps[["false_alarms_per_day", "recall", "attacked"]].unstack(["setup", "model"])
    per_sensor.columns = [f"{m} | {st} | {c}" for c, st, m in per_sensor.columns]
    per_sensor = zones.join(per_sensor)
    nb = fb2.nb_.get("temperature", {})
    per_sensor.insert(0, "temperature_neighbours", [", ".join(t for t, _, _ in nb.get(sid, [])) for sid in per_sensor.index])
    per_sensor.to_csv(rep / "transfer_per_sensor.csv")

    runs.to_csv(rep / "transfer_runs.csv", index=False)
    summary.to_csv(rep / "transfer_summary.csv", index=False)
    scen.to_csv(rep / "transfer_per_scenario.csv")
    st2.to_csv(rep / "transfer_stage2.csv", index=False)
    thr.to_csv(rep / "transfer_thresholds.csv", index=False)
    figure(summary, rep / "figures" / "transfer_f1_false_alarms.png")

    m1, m2 = _meta(cfg1), _meta(cfg2)
    audit = "\n".join([
        "| | Greenhouse-1 | Greenhouse-2 |", "|---|---|---|",
        f"| sensors | {len(m1['sensors'])} | {len(m2['sensors'])} |",
        f"| study window | {cfg1['data']['start_after']} -> {cfg1['data']['end_before']} | "
        f"{cfg2['data']['start_after']} -> {cfg2['data']['end_before']} |",
        f"| grid cells missing after cleaning | {m1['cleaning']['grid_missing_%']} % | "
        f"{m2['cleaning']['grid_missing_%']} % |",
        f"| test period starts | {m1['cuts']['val_end']} | {m2['cuts']['val_end']} |",
        f"| attack events per scenario (train/val/test) | {cfg1['attacks']['events_per_scenario']} | "
        f"{cfg2['attacks']['events_per_scenario']} |"])
    (rep / "greenhouse_comparison.md").write_text(markdown(summary, scen, st2, thr, audit, cfg2, args.placements, per_sensor),
                                                 encoding="utf-8")
    show = summary[summary["model"].isin(["xgboost", "isolation_forest"])]
    log.info("\n%s", show[["model", "setup", "anomalous_%_mean", "f1_mean", "f1_min", "f1_max", "pr_auc_mean",
                           "false_alarms_per_sensor_day_mean", "event_recall_mean"]].round(3).to_string(index=False))
    log.info("\n%s", st2.round(3).to_string(index=False))
    log.info("Written to %s", rep)


if __name__ == "__main__":
    main()
