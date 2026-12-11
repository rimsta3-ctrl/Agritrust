"""PROTOTYPE: dashboard to watch the sensors and the alerts raised by the detectors.

Run (after the pipeline has been run once):
    streamlit run app/streamlit_app.py

It loads the saved feature builder and models; nothing is retrained here.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from agri_anomaly.alerts import ClueExplainer, budget_threshold, incidents, with_second_line  # noqa: E402
from agri_anomaly.attacks import AttackSimulator  # noqa: E402
from agri_anomaly.config import load_config, resolve_path  # noqa: E402
from agri_anomaly.pipeline import _feature_names, _meta, load_models, pick_stage1  # noqa: E402

CAT_COLORS = {"outlier": "rgba(209,73,91,0.25)", "fault": "rgba(237,174,73,0.30)",
              "falsification": "rgba(0,121,140,0.25)"}
TYPE_COLORS = {"outlier": "#d1495b", "fault": "#e09f1f", "falsification": "#00798c"}

st.set_page_config(page_title="Greenhouse IoT - anomaly & falsification detector", layout="wide")


# ----------------------------------------------------------------------------- loading
@st.cache_resource
def load_everything():
    cfg = load_config(ROOT / "config.yaml")
    try:
        meta = _meta(cfg)
        fb = joblib.load(resolve_path(cfg, "models") / "feature_builder.joblib")
        s1, s2 = load_models(cfg)
        names = _feature_names(cfg)
    except FileNotFoundError:
        return None
    if not s1:
        return None
    return cfg, meta, fb, s1, s2, names


@st.cache_data
def load_split(name: str) -> pd.DataFrame:
    cfg = load_config(ROOT / "config.yaml")
    return pd.read_parquet(resolve_path(cfg, "processed") / f"{name}.parquet")


@st.cache_data(show_spinner="Computing features...")
def features_for(mode: str, sensor: str, scenario: str, start: str, steps: int, intensity: float,
                 variable: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg, meta, fb, *_ = load_everything()
    if mode == "simulated":
        frame = load_split("test_attacked")
        events = pd.read_csv(resolve_path(cfg, "reports") / "attack_log.csv", parse_dates=["start", "end"])
        events = events[events["split"] == "test"]
    else:
        sim = AttackSimulator(cfg["attacks"], cfg["data"]["variables"], meta["freq"], seed=cfg["project"]["seed"])
        frame, events = sim.inject_one(load_split("test"), sensor, scenario, pd.Timestamp(start), steps,
                                       intensity, variable)
    return fb.transform(frame), events


@st.cache_resource(show_spinner="Preparing the clue explainer...")
def load_explainer() -> ClueExplainer:
    cfg, meta, _, _, _, names = load_everything()
    tc = pd.read_parquet(resolve_path(cfg, "features") / "train_clean.parquet", columns=names)
    return ClueExplainer(meta["freq"]).fit(tc, names)


@st.cache_data(show_spinner="Scoring the validation period...")
def validation_scores(model_name: str) -> tuple[np.ndarray, np.ndarray]:
    cfg, _, _, s1, _, names = load_everything()
    va = pd.read_parquet(resolve_path(cfg, "features") / "val_attacked.parquet")
    return s1[model_name].anomaly_score(va[names], va["sensor_id"].to_numpy()), va["label"].to_numpy()


def score_sensor(F: pd.DataFrame, sensor: str, model_name: str):
    _, _, _, s1, s2, names = load_everything()
    sub = F[F["sensor_id"] == sensor].reset_index(drop=True)
    model = s1[model_name]
    scores = model.anomaly_score(sub[names], sub["sensor_id"].to_numpy())
    best2 = max(s2, key=lambda k: getattr(s2[k], "val_macro_f1", 0)) if s2 else None
    types = s2[best2].predict(sub[names]) if best2 else np.full(len(sub), "anomaly", dtype=object)
    return sub, scores, types


# ----------------------------------------------------------------------------- figure
def make_figure(sub, variable, scores, thr, types, upto=None, flagged=None):
    flagged = scores >= thr if flagged is None else np.asarray(flagged, dtype=bool)
    if upto is not None:
        keep = np.arange(len(sub)) <= upto
        sub, scores, types, flagged = sub[keep], scores[keep], types[keep], flagged[keep]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.05)
    if f"{variable}_clean" in sub:
        fig.add_trace(go.Scattergl(x=sub["timestamp"], y=sub[f"{variable}_clean"], name="original value",
                                   line=dict(color="#bbbbbb", width=1)), 1, 1)
    fig.add_trace(go.Scattergl(x=sub["timestamp"], y=sub[variable], name="received value",
                               line=dict(color="#222222", width=1)), 1, 1)
    for t in ("outlier", "fault", "falsification"):
        m = flagged & (types == t)
        if m.any():
            fig.add_trace(go.Scattergl(x=sub["timestamp"][m], y=sub[variable][m], mode="markers",
                                       name=f"alert: {t}", marker=dict(color=TYPE_COLORS[t], size=6)), 1, 1)
    fig.add_trace(go.Scattergl(x=sub["timestamp"], y=scores, name="anomaly score",
                               line=dict(color="#3b6ea5", width=1)), 2, 1)
    fig.add_hline(y=thr, line=dict(color="red", dash="dash", width=1), row=2, col=1)
    for _, ev in sub[sub["event_id"] >= 0].groupby("event_id"):
        fig.add_vrect(x0=ev["timestamp"].iloc[0], x1=ev["timestamp"].iloc[-1], line_width=0,
                      fillcolor=CAT_COLORS.get(ev["category"].iloc[0], "rgba(128,128,128,0.2)"),
                      annotation_text=ev["scenario"].iloc[0], annotation_position="top left",
                      annotation_font_size=10)
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08))
    fig.update_yaxes(title_text=variable, row=1, col=1)
    fig.update_yaxes(title_text="score", row=2, col=1)
    return fig


# ----------------------------------------------------------------------------- page
loaded = load_everything()
st.title("Greenhouse IoT - anomaly & falsification detector")
if loaded is None:
    st.error("No trained models found. Run the pipeline first:  `python scripts/run_all.py --synthetic`  "
             "(or without --synthetic once Greenhouse-1.xlsx is in data/raw/).")
    st.stop()
cfg, meta, fb, s1, s2, names = loaded
st.caption(f"Data source: **{meta['source']}** - time step {meta['freq']} - test period from "
           f"{meta['cuts']['val_end']}. Shaded areas = ground truth (simulated); coloured dots = alerts.")

with st.sidebar:
    st.header("Data")
    mode_label = st.radio("Attacks shown", ["Simulated test attacks", "Inject my own attack"])
    mode = "simulated" if mode_label.startswith("Simulated") else "custom"
    sensor = st.selectbox("Sensor", meta["sensors"])
    variable = st.selectbox("Variable", cfg["data"]["variables"])

    scenario, start, steps, intensity, attack_var = "", "", 0, 0.0, ""
    if mode == "custom":
        st.header("Attack to inject")
        scenario = st.selectbox("Scenario", list(cfg["attacks"]["scenarios"]))
        spec = cfg["attacks"]["scenarios"][scenario]
        st.caption(f"category: **{spec['category']}**")
        test_ts = load_split("test")
        ts = test_ts.loc[test_ts["sensor_id"] == sensor, "timestamp"]
        days = pd.date_range(ts.min().ceil("D"), ts.max().floor("D"), freq="6h")
        start = str(st.select_slider("Start", options=list(days), value=days[len(days) // 2],
                                     format_func=lambda d: d.strftime("%d %b %H:%M")))
        hours = st.slider("Duration (hours)", 0.25, 24.0, 4.0, 0.25)
        steps = max(1, int(pd.Timedelta(hours=hours) / pd.Timedelta(meta["freq"])))
        if spec.get("intensity"):
            lo, hi = spec["intensity"]
            label = "Days back" if scenario == "replay" else "Intensity (x sensor std)"
            intensity = float(st.slider(label, float(lo), float(hi), float(np.mean([lo, hi])),
                                        1.0 if scenario == "replay" else 0.1))
        attack_var = "all" if spec.get("variables") == "all" else variable

    st.header("Detector")
    default = pick_stage1(s1, "best_unsupervised")
    model_name = st.selectbox("Stage-1 model", list(s1), index=list(s1).index(default),
                              format_func=lambda k: f"{k} ({s1[k].kind})")
    thr_mode = st.radio("Alert threshold", ["Best F1 on validation", "Alarm budget"],
                        help="Alarm budget: the threshold that gives at most N false alarms per sensor and per "
                             "day on the validation period.")
    budget = None
    if thr_mode == "Alarm budget":
        budget = st.number_input("False alarms per sensor per day", 0.1, 20.0, 1.0, 0.5)
    acfg = cfg.get("alerts", {})
    z_thr = acfg.get("second_line_zscore")
    second = st.checkbox("Second line: greenhouse-wide check", value=False, disabled=z_thr is None or
                         "zscore_baseline" not in s1,
                         help="Also alert when the z-score rule, which compares the sensor with the median of ALL "
                              "sensors, passes a strict threshold. Helps when several neighbours are attacked "
                              "together (stress tests), at the cost of a few more false alarms.")

try:
    F, events = features_for(mode, sensor, scenario, start, steps, intensity, attack_var)
except ValueError as e:
    st.warning(str(e))
    st.stop()
sub, scores, types = score_sensor(F, sensor, model_name)
with st.sidebar:
    calib = float(s1[model_name].threshold)
    if budget is not None:
        s_va, y_va = validation_scores(model_name)
        calib = float(budget_threshold(s_va, y_va, budget, meta["freq"]))
    lo, hi = float(np.quantile(scores, 0.01)), float(np.quantile(scores, 0.999))
    lo, hi = min(lo, calib), max(hi, calib * 1.5 if calib > 0 else hi)
    thr = st.slider("Fine-tune the threshold", lo, hi, calib, (hi - lo) / 200 or 0.01,
                    help="Starts at the threshold chosen above; move it to see the trade-off.")
    st.header("Live replay")
    speed = st.slider("Steps per frame", 6, 288, 48)
    play = st.button("Play the test period as a live stream")

zs = s1["zscore_baseline"].anomaly_score(sub[names], sub["sensor_id"].to_numpy()) if second else None
flagged = with_second_line(scores >= thr, zs, z_thr if second else None)
truth = sub["label"].to_numpy() == 1
tp = int((flagged & truth).sum())
inc, inc_ids = incidents(sub, flagged, scores, types, acfg.get("merge_gap", "30min"), int(acfg.get("min_alerts", 1)))
c = st.columns(6)
c[0].metric("Time steps", f"{len(sub):,}")
c[1].metric("Alerts", f"{int(flagged.sum()):,}")
c[2].metric("Incidents", f"{len(inc):,}", help="Alerts less than 30 min apart on this sensor form one incident")
c[3].metric("True anomalous steps", f"{int(truth.sum()):,}")
c[4].metric("Precision", f"{tp / max(1, flagged.sum()):.0%}")
c[5].metric("Recall", f"{tp / max(1, truth.sum()):.0%}")

chart = st.empty()
if play:
    for upto in range(0, len(sub), speed):
        chart.plotly_chart(make_figure(sub, variable, scores, thr, types, upto, flagged), width="stretch",
                           key=f"live_{upto}")
        time.sleep(0.05)
else:
    chart.plotly_chart(make_figure(sub, variable, scores, thr, types, flagged=flagged), width="stretch")

st.subheader("Incidents")
if len(inc):
    explainer = load_explainer()
    n_clues = int(acfg.get("clues", 3))
    ev_ids, scen = sub["event_id"].to_numpy(), sub["scenario"].to_numpy()
    rows = []
    for _, r in inc.iterrows():
        mask = inc_ids == r["incident"]
        truth_scen = pd.Series(scen[mask & (ev_ids >= 0)]).value_counts()
        rows.append({"start": r["start"], "end": r["end"], "alerts": int(r["alerts"]),
                     "duration (min)": int(r["duration_min"]), "predicted type": r["type"],
                     "clues": " | ".join(explainer.explain(sub.iloc[int(r["peak_row"])], s1[model_name], n_clues)),
                     "true scenario": truth_scen.index[0] if len(truth_scen) else "none (false alarm)"})
    st.dataframe(pd.DataFrame(rows), width="stretch", height=280, hide_index=True,
                 column_config={"clues": st.column_config.TextColumn(width="large")})
else:
    st.info("No incident for this sensor with these settings.")

with st.expander("All flagged readings"):
    alerts = sub.loc[flagged, ["timestamp", variable]].copy()
    alerts["score"] = scores[flagged].round(3)
    alerts["predicted type"] = types[flagged]
    alerts["true category"] = sub.loc[flagged, "category"].to_numpy()
    alerts["true scenario"] = sub.loc[flagged, "scenario"].to_numpy()
    st.dataframe(alerts, width="stretch", height=260, hide_index=True)
with st.expander("Ground-truth event log for this sensor"):
    st.dataframe(events[events["sensor_id"] == sensor], width="stretch", hide_index=True)
