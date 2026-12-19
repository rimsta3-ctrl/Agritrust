import pandas as pd

from agri_anomaly.config import load_config
from agri_anomaly.data import load_raw

MAPPING = {"timestamp": ["Date", "Time"], "sensor_id": "auto", "temperature": "Onboard Temperature",
           "humidity": "Onboard Humidity", "rssi": "RSSI", "snr": "SNR"}


def test_config_extends_only_changes_what_it_lists(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "paths: {raw_file: a.xlsx, reports: reports}\n"
        "data: {start_after: '2020-01-01', split: {train: 0.6, val: 0.2, test: 0.2}}\n"
        "models: {threshold: {strategy: f1}}\n", encoding="utf-8")
    (tmp_path / "child.yaml").write_text(
        "extends: base.yaml\npaths: {raw_file: b.xlsx}\ndata: {start_after: '2020-10-07'}\n", encoding="utf-8")
    cfg = load_config(tmp_path / "child.yaml")
    assert cfg["paths"] == {"raw_file": "b.xlsx", "reports": "reports"}          # merged key by key
    assert cfg["data"]["start_after"] == "2020-10-07"
    assert cfg["data"]["split"] == {"train": 0.6, "val": 0.2, "test": 0.2}      # inherited
    assert cfg["models"]["threshold"]["strategy"] == "f1"
    assert "extends" not in cfg and cfg["_root"] == str(tmp_path.resolve())


def test_greenhouse2_config_keeps_the_method_of_greenhouse1():
    g1, g2 = load_config(), load_config(load_config()["_root"] + "/config_greenhouse2.yaml")
    for key in ("features", "models", "alerts", "stress"):
        assert g1[key] == g2[key]
    assert g1["attacks"]["scenarios"] == g2["attacks"]["scenarios"]
    assert g2["paths"]["raw_file"].endswith("Greenhouse-2.xlsx") and g2["paths"]["models"] != g1["paths"]["models"]


def test_sheet_pattern_skips_summary_sheets(tmp_path):
    path = tmp_path / "gh.xlsx"
    rows = pd.DataFrame({"Date": ["2020-10-08", "2020-10-08"], "Time": ["10:00:00", "10:05:00"],
                         "Onboard Temperature": [21.0, 21.1], "Onboard Humidity": [55.0, 55.2],
                         "RSSI": [-109, -110], "SNR": [7.0, 6.5]})
    with pd.ExcelWriter(path) as xw:
        rows.to_excel(xw, sheet_name="AF49", index=False)
        rows.to_excel(xw, sheet_name="AF50", index=False)
        rows.to_excel(xw, sheet_name="TEMP", index=False)          # same columns: would be read as a sensor
        pd.DataFrame({"Sensor": ["AF49"], "Start Date": ["2020-07-15"]}).to_excel(xw, sheet_name="START-END",
                                                                                   index=False)
    df = load_raw(path, MAPPING, sheet_pattern=r"AF\d+")
    assert sorted(df["sensor_id"].unique()) == ["AF49", "AF50"] and len(df) == 4
    assert "TEMP" in set(load_raw(path, MAPPING)["sensor_id"])            # without the pattern it slips in
