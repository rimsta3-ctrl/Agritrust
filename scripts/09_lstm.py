"""Phase 3, step 3: evaluate the LSTM autoencoder (the last model of the subject sheet not yet evaluated).

Trained like the other unsupervised models: on clean training data, with the compact feature set. A small grid
is tried on VALIDATION (window length, hidden size, how the error becomes a score); the best setting is then
evaluated ONCE on the test period, next to the frozen v2 Isolation Forest and dense autoencoder.

Writes to reports/lstm/:
    lstm_validation.csv     every setting tried, with its validation F1 and PR-AUC
    lstm_test.csv           the chosen setting against Isolation Forest and the dense autoencoder (test)
    lstm_per_scenario.csv   share of readings flagged, sustained detection and delay per scenario (test)
and saves the chosen model to models/extra/lstm_autoencoder.joblib (the v2 models are not touched).
"""
import argparse
import itertools
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agri_anomaly.config import load_config, resolve_path  # noqa: E402
from agri_anomaly.evaluate import binary_metrics, choose_threshold, timed_scores  # noqa: E402
from agri_anomaly.models.deep import LSTMAutoencoderDetector  # noqa: E402
from agri_anomaly.pipeline import _feature_names, load_models, model_columns  # noqa: E402
from agri_anomaly.stress import _runs  # noqa: E402
from agri_anomaly.utils import get_logger, set_seed  # noqa: E402

log = get_logger("lstm")
WINDOWS = {"1h": 12, "2h": 24, "4h": 48}
HIDDEN = [16, 32]
SCORES = [("window", "mean"), ("last", "mean"), ("last", "max")]


def per_scenario(te: pd.DataFrame, pred: np.ndarray, step_min: float, min_run: int = 3) -> pd.DataFrame:
    runs = _runs(pred, te["event_id"].to_numpy(), min_run)
    scen = te.loc[te["event_id"] >= 0].drop_duplicates("event_id").set_index("event_id")["scenario"]
    runs = runs.join(scen)
    runs["sustained"] = runs["longest_run"] >= min_run
    return runs.groupby("scenario").agg(events=("detected", "size"), point_recall=("point_recall", "mean"),
                                        sustained_recall=("sustained", "mean"),
                                        sustained_delay_min=("sustained_step", lambda x: x.mean() * step_min))


def main(cfg: dict) -> None:
    set_seed(cfg["project"]["seed"])
    feat, mdir = resolve_path(cfg, "features"), resolve_path(cfg, "models")
    out = resolve_path(cfg, "reports") / "lstm"
    out.mkdir(parents=True, exist_ok=True)
    names = _feature_names(cfg)
    cols = model_columns(cfg, names, "unsupervised")
    keep = ["sensor_id", "timestamp", "label", "scenario", "event_id"]
    tc = pd.read_parquet(feat / "train_clean.parquet", columns=["sensor_id"] + cols)
    va = pd.read_parquet(feat / "val_attacked.parquet", columns=keep + cols)
    te = pd.read_parquet(feat / "test_attacked.parquet")
    y_va, g_va = va["label"].to_numpy(), va["sensor_id"].to_numpy()
    thr_cfg = cfg["models"]["threshold"]
    base = {k: v for k, v in cfg["models"]["stage1"]["lstm_autoencoder"].items() if k != "enabled"}

    rows, best = [], None
    for (wname, w), h in itertools.product(WINDOWS.items(), HIDDEN):
        params = dict(base, window=w, hidden=h, epochs=20, patience=3, max_train_samples=150000)
        m = LSTMAutoencoderDetector(seed=cfg["project"]["seed"], **params)
        t0 = time.perf_counter()
        m.fit(tc[cols], None, tc["sensor_id"].to_numpy())
        train_s = time.perf_counter() - t0
        for on, agg in SCORES:
            m.params.update(score_on=on, score_agg=agg)
            s = m.score(va[cols], g_va)
            thr = choose_threshold(s, y_va, thr_cfg["strategy"], thr_cfg["target_fpr"])
            met = binary_metrics(y_va, s, (s >= thr).astype(int))
            rows.append({"window": wname, "hidden": h, "score_on": on, "score_agg": agg, "epochs": len(m.history),
                         "train_s": round(train_s, 1), "val_f1": met["f1"], "val_pr_auc": met["pr_auc"],
                         "val_fpr": met["fpr"]})
            log.info("window %-3s hidden %2d score %-6s/%-4s | val F1 %.3f PR-AUC %.3f", wname, h, on, agg,
                     met["f1"], met["pr_auc"])
            if best is None or met["f1"] > best[0]:
                best = (met["f1"], m, dict(score_on=on, score_agg=agg), thr)
        # keep only the best model in memory
        if best[1] is not m:
            del m
    grid = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
    grid.round(4).to_csv(out / "lstm_validation.csv", index=False)

    _, lstm, score_params, thr = best
    lstm.params.update(score_params)
    lstm.threshold, lstm.val_f1 = thr, best[0]
    lstm.save(mdir / "extra" / "lstm_autoencoder.joblib")
    log.info("chosen on validation: window %s, hidden %s, score %s", lstm.params["window"], lstm.params["hidden"],
             score_params)

    s1, _ = load_models(cfg)
    X, y, g = te[names], te["label"].to_numpy(), te["sensor_id"].to_numpy()
    days = (te["timestamp"].max() - te["timestamp"].min()) / pd.Timedelta("1D")
    step_min = 5.0
    res, scen = [], []
    for name, model in (("isolation_forest", s1["isolation_forest"]), ("autoencoder", s1["autoencoder"]),
                        ("lstm_autoencoder", lstm)):
        s, us = timed_scores(model, X, g)
        p = (s >= model.threshold).astype(int)
        met = binary_metrics(y, s, p)
        res.append({"model": name, "val_f1": model.val_f1, **met, "false_alarms_per_day": met["fp"] / days,
                    "inference_us_per_sample": us})
        sc = per_scenario(te, p, step_min).reset_index()
        sc.insert(0, "model", name)
        scen.append(sc)
    res = pd.DataFrame(res)
    res.round(4).to_csv(out / "lstm_test.csv", index=False)
    scen = pd.concat(scen, ignore_index=True)
    scen.round(4).to_csv(out / "lstm_per_scenario.csv", index=False)
    log.info("\nTEST\n%s", res[["model", "val_f1", "precision", "recall", "f1", "pr_auc", "fpr",
                                "false_alarms_per_day", "inference_us_per_sample"]].round(3).to_string(index=False))
    log.info("\nPER SCENARIO (test)\n%s", scen.pivot(index="scenario", columns="model",
                                                    values=["point_recall", "sustained_delay_min"]).round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to config.yaml (default: project root)")
    main(load_config(ap.parse_args().config))
