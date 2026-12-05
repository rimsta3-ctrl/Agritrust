"""Reproduce the v1 -> v2 comparison (professors' feedback, Dec 2026), unsupervised models only.

1. Ablation on the VALIDATION period: each change added one at a time (this is how v2 was chosen).
2. Robustness on the TEST period: v1 vs v2 over three different placements of the simulated attacks.
Writes reports/ablation_validation.csv and reports/robustness_seeds.csv. Needs 01 and 02 run first.
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from agri_anomaly.attacks import AttackSimulator  # noqa: E402
from agri_anomaly.config import load_config, resolve_path  # noqa: E402
from agri_anomaly.evaluate import binary_metrics, choose_threshold  # noqa: E402
from agri_anomaly.features import FeatureBuilder  # noqa: E402
from agri_anomaly.models.classical import IsolationForestDetector, OneClassSVMDetector, ZScoreBaseline  # noqa: E402
from agri_anomaly.models.deep import AutoencoderDetector  # noqa: E402
from agri_anomaly.pipeline import _meta  # noqa: E402

CTX = ["rssi_dev", "snr_dev", "hour_sin", "hour_cos", "gap"]
V1_MODELS = {"isolation_forest": dict(n_estimators=200, max_samples=512),
             "one_class_svm": dict(nu=0.02, gamma="scale", max_train_samples=8000),
             "autoencoder": dict(hidden=[32, 8], epochs=30, batch_size=512, lr=1e-3, patience=4, max_train_samples=300000)}
STEPS = [  # name, neighbours, dewpoint, feature selection, tuned settings
    ("A. v1 (first report)", False, False, None, False),
    ("B. + virtual sensor (temperature, humidity)", True, False, None, False),
    ("C. + dew-point virtual sensor", True, True, None, False),
    ("D. + compact feature set", True, True, "compact", False),
    ("E. + tuned settings (= v2)", True, True, "compact", True),
]
CLASSES = {"isolation_forest": IsolationForestDetector, "one_class_svm": OneClassSVMDetector,
           "autoencoder": AutoencoderDetector}


def builder(cfg, freq, nb, dew):
    f = cfg["features"]
    return FeatureBuilder(cfg["data"]["variables"], cfg["data"].get("network_variables", []), freq,
                          f["short_window"], f["long_window"], f["corr_window"],
                          neighbours=dict(f.get("neighbours", {}), enabled=nb), dewpoint=dew)


def columns(cfg, names, select):
    if select == "compact":
        return [c for c in names if any(p in c for p in cfg["features"]["unsupervised_features"])]
    return names


def models(cfg, tuned):
    seed = cfg["project"]["seed"]
    out = {}
    for name, cls in CLASSES.items():
        p = {k: v for k, v in cfg["models"]["stage1"][name].items() if k != "enabled"} if tuned else V1_MODELS[name]
        out[name] = cls(seed=seed, **p)
    return out


def evaluate(model, Fv, Ft, cols):
    sv = model.score(Fv[cols])
    thr = choose_threshold(sv, Fv["label"].to_numpy())
    mv = binary_metrics(Fv["label"].to_numpy(), sv, (sv >= thr).astype(int))
    mt = None
    if Ft is not None:
        st = model.score(Ft[cols])
        mt = binary_metrics(Ft["label"].to_numpy(), st, (st >= thr).astype(int))
    return mv, mt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    proc, rep = resolve_path(cfg, "processed"), resolve_path(cfg, "reports")
    freq = _meta(cfg)["freq"]
    tr = pd.read_parquet(proc / "train.parquet").assign(label=0, category="normal", scenario="normal", event_id=-1)
    va = pd.read_parquet(proc / "val_attacked.parquet")

    rows = []
    for step, nb, dew, select, tuned in STEPS:
        fb = builder(cfg, freq, nb, dew).fit(tr)
        Ftr, Fva = fb.transform(tr), fb.transform(va)
        cols = columns(cfg, fb.feature_names_, select)
        for name, m in models(cfg, tuned).items():
            m.fit(Ftr[cols])
            mv, _ = evaluate(m, Fva, None, cols)
            rows.append({"step": step, "model": name, "features": len(cols),
                         "val_f1": round(mv["f1"], 3), "val_pr_auc": round(mv["pr_auc"], 3)})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(rep / "ablation_validation.csv", index=False)

    # robustness: v1 vs v2 on three placements of the attacks (models trained once on clean data)
    va0, te0 = pd.read_parquet(proc / "val.parquet"), pd.read_parquet(proc / "test.parquet")
    versions = {"v1": STEPS[0], "v2": STEPS[-1]}
    fitted = {}
    for ver, (_, nb, dew, select, tuned) in versions.items():
        fb = builder(cfg, freq, nb, dew).fit(tr)
        Ftr = fb.transform(tr)
        cols = columns(cfg, fb.feature_names_, select)
        ms = models(cfg, tuned)
        for m in ms.values():
            m.fit(Ftr[cols])
        z = ZScoreBaseline(seed=0).fit(Ftr[fb.feature_names_]) if ver == "v1" else None
        fitted[ver] = (fb, cols, ms, z)
    rows = []
    for seed in (42, 7, 2026):
        v = AttackSimulator(cfg["attacks"], cfg["data"]["variables"], freq, seed=seed + 200)
        t = AttackSimulator(cfg["attacks"], cfg["data"]["variables"], freq, seed=seed + 300)
        vat, _ = v.inject(va0, "val", cfg["attacks"]["events_per_scenario"]["val"])
        tet, _ = t.inject(te0, "test", cfg["attacks"]["events_per_scenario"]["test"])
        for ver, (fb, cols, ms, z) in fitted.items():
            Fv, Ft = fb.transform(vat), fb.transform(tet)
            items = list(ms.items()) + ([("zscore_baseline", z)] if z is not None else [])
            for name, m in items:
                use = fb.feature_names_ if name == "zscore_baseline" else cols
                _, mt = evaluate(m, Fv, Ft, use)
                rows.append({"seed": seed, "version": ver, "model": name, "test_f1": round(mt["f1"], 3),
                             "test_pr_auc": round(mt["pr_auc"], 3), "test_fpr": round(mt["fpr"], 4)})
        print("placement", seed, "done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(rep / "robustness_seeds.csv", index=False)
    print(d.groupby(["model", "version"])[["test_f1", "test_pr_auc", "test_fpr"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
