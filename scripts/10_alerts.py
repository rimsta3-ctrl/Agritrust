"""Phase 3, step 4: alerts an operator can use - incidents, plain-word clues and an alarm budget.

1. On VALIDATION, choose how many alerts an incident needs before it is shown (alerts.min_alerts).
2. On TEST, count what the operator would see: flagged readings, incidents, false incidents per day, and the
   share of attacks covered by an incident - for Isolation Forest, Isolation Forest + second line, and XGBoost.
3. Alarm budget: thresholds set on validation for at most N false alarms per sensor and per day, then tested.
4. Examples of incidents with their clues (for the report and the demo).

Writes to reports/alerts/: min_alerts_validation.csv, incidents_test.csv, alarm_budget_test.csv,
incident_examples.csv and incident_examples.md. Needs the v2 pipeline and scripts/07_stress_tests.py first.
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from agri_anomaly.alerts import (ClueExplainer, budget_threshold, incident_metrics, incidents,  # noqa: E402
                                 with_second_line)
from agri_anomaly.config import load_config, resolve_path  # noqa: E402
from agri_anomaly.evaluate import binary_metrics  # noqa: E402
from agri_anomaly.pipeline import _feature_names, _meta, load_models  # noqa: E402
from agri_anomaly.utils import get_logger  # noqa: E402

log = get_logger("alerts")


def detectors(s1: dict, z_thr: float) -> dict:
    """name -> function(F, names) returning (scores, flagged)."""
    iso, xgb, z = s1["isolation_forest"], s1["xgboost"], s1["zscore_baseline"]

    def run(model):
        def f(F, names):
            s = model.anomaly_score(F[names], F["sensor_id"].to_numpy())
            return s, s >= model.threshold
        return f

    def second(F, names):
        s, flagged = run(iso)(F, names)
        return s, with_second_line(flagged, z.anomaly_score(F[names], F["sensor_id"].to_numpy()), z_thr)

    return {"isolation_forest": run(iso), "isolation_forest + second line": second, "xgboost": run(xgb)}


def main(cfg: dict) -> None:
    feat, rep = resolve_path(cfg, "features"), resolve_path(cfg, "reports")
    out = rep / "alerts"
    out.mkdir(parents=True, exist_ok=True)
    names = _feature_names(cfg)
    freq = _meta(cfg)["freq"]
    acfg = cfg["alerts"]
    s1, s2 = load_models(cfg)
    best2 = max(s2, key=lambda k: getattr(s2[k], "val_macro_f1", 0))
    va = pd.read_parquet(feat / "val_attacked.parquet")
    te = pd.read_parquet(feat / "test_attacked.parquet")
    dets = detectors(s1, acfg.get("second_line_zscore"))

    # ---- 1. min_alerts, chosen on validation (Isolation Forest, the default detector)
    _, f_va = dets["isolation_forest"](va, names)
    rows = [{"min_alerts": k, **incident_metrics(va, f_va, acfg["merge_gap"], k)} for k in (1, 2, 3, 4)]
    tab = pd.DataFrame(rows)
    # rule: fewest false incidents while still covering at least 95 % of the attacks covered with min_alerts = 1
    ok = tab[tab["events_found"] >= 0.95 * tab.loc[0, "events_found"]]
    chosen = int(ok.loc[ok["false_incidents_per_day"].idxmin(), "min_alerts"])
    tab["chosen"] = tab["min_alerts"] == chosen
    tab.round(4).to_csv(out / "min_alerts_validation.csv", index=False)
    log.info("min_alerts on validation (Isolation Forest):\n%s", tab.round(3).to_string(index=False))

    # ---- 2. what the operator sees on test
    rows = []
    for name, det in dets.items():
        s, f = det(te, names)
        m = binary_metrics(te["label"].to_numpy(), s, f.astype(int))
        for k in sorted({1, chosen}):
            rows.append({"detector": name, "min_alerts": k, "f1": m["f1"], "recall": m["recall"],
                         **incident_metrics(te, f, acfg["merge_gap"], k)})
    inc_te = pd.DataFrame(rows)
    inc_te.round(4).to_csv(out / "incidents_test.csv", index=False)
    log.info("operator view on test:\n%s", inc_te.round(3).to_string(index=False))

    # ---- 3. alarm budget: thresholds from validation, results on test
    rows = []
    days = (te["timestamp"].max() - te["timestamp"].min()) / pd.Timedelta("1D")
    for name in ("isolation_forest", "xgboost"):
        model = s1[name]
        s_va = model.anomaly_score(va[names], va["sensor_id"].to_numpy())
        s_te = model.anomaly_score(te[names], te["sensor_id"].to_numpy())
        for budget in (None, 0.5, 1, 2, 5):
            thr = model.threshold if budget is None else budget_threshold(s_va, va["label"].to_numpy(), budget, freq)
            f = s_te >= thr
            m = binary_metrics(te["label"].to_numpy(), s_te, f.astype(int))
            rows.append({"detector": name, "budget_per_sensor_day": budget if budget is not None else "best F1",
                         "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                         "false_alarms_per_day": m["fp"] / days,
                         **{k: v for k, v in incident_metrics(te, f, acfg["merge_gap"], chosen).items()
                            if k in ("false_incidents_per_day", "events_found")}})
    bud = pd.DataFrame(rows)
    bud.round(4).to_csv(out / "alarm_budget_test.csv", index=False)
    log.info("alarm budget (test):\n%s", bud.round(3).to_string(index=False))

    # ---- 4. example incidents with their clues (Isolation Forest, test)
    tc = pd.read_parquet(feat / "train_clean.parquet")
    ex = ClueExplainer(freq).fit(tc, names)
    s, f = dets["isolation_forest"](te, names)
    types = s2[best2].predict(te[names])
    inc, ids = incidents(te, f, s, types, acfg["merge_gap"], chosen)
    ev = te["event_id"].to_numpy()
    scen = te["scenario"].to_numpy()
    attacked = pd.Series(ev[ids >= 0] >= 0).groupby(ids[ids >= 0]).sum()
    inc["attacked_readings"] = inc["incident"].map(attacked).fillna(0).astype(int)
    main_scen = pd.Series(scen[(ids >= 0) & (ev >= 0)]).groupby(ids[(ids >= 0) & (ev >= 0)]).agg(
        lambda x: x.value_counts().index[0])
    inc["true_scenario"] = inc["incident"].map(main_scen).fillna("none (false incident)")
    cat = dict(zip(te["scenario"], te["category"]))
    inc["true_category"] = inc["true_scenario"].map(cat).fillna("normal")
    picks = pd.concat([inc[inc["attacked_readings"] > 0].sort_values("max_score", ascending=False)
                       .drop_duplicates("true_scenario"),
                       inc[inc["attacked_readings"] == 0].sort_values("alerts", ascending=False).head(3)])
    picks["clues"] = [" | ".join(ex.explain(te.iloc[r], s1["isolation_forest"], acfg["clues"])) for r in picks["peak_row"]]
    picks["xgboost_clues"] = [" | ".join(ex.explain(te.iloc[r], s1["xgboost"], acfg["clues"])) for r in picks["peak_row"]]
    cols = ["sensor_id", "start", "end", "alerts", "type", "true_category", "true_scenario", "clues", "xgboost_clues"]
    picks[cols].to_csv(out / "incident_examples.csv", index=False)
    (out / "incident_examples.md").write_text(picks[cols].to_markdown(index=False), encoding="utf-8")
    log.info("example incidents:\n%s", picks[["sensor_id", "start", "alerts", "type", "true_scenario", "clues"]]
             .to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to config.yaml (default: project root)")
    main(load_config(ap.parse_args().config))
