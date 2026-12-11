# AI-based detection of anomalous and falsified IoT sensor data for smart agriculture

Tutored project (projet tutoré). The aim is to detect anomalous or falsified measurements from greenhouse LoRaWAN
sensors **and to say what kind of anomaly each one is**: outlier, sensor fault or falsification.

* Dataset: LoRaWAN greenhouse monitoring datasets, [Zenodo 5793685](https://zenodo.org/records/5793685),
  file `Greenhouse-1.xlsx` (32.1 MB, MD5 `4bf157516b3b576abe30550c65ce75d9`): one sheet per sensor (AF16 to AF42),
  columns `Date | Time | Onboard Temperature | Onboard Humidity | RSSI | SNR`, 668,368 messages.
  Study window: **17 April 2020 06:38 to 3 July 2020 06:00**, the period when all 27 sensors were in the
  greenhouse (see `reports/data_audit.md`).

```
raw data → 1 DATA → 2 SIMULATION → 3 FEATURES → 4 MODELS (stage 1 detect, stage 2 qualify) → 5 EVALUATION → 6 DASHBOARD
```

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# real data: data/raw/Greenhouse-1.xlsx (about 4 min; the first read of the .xlsx takes about 1 min)
python scripts/run_all.py

# without the dataset: synthetic greenhouse data, only to check the code
python scripts/run_all.py --synthetic

# dashboard
streamlit run app/streamlit_app.py

# tests
pytest -q
```

You can also run the stages one by one, which is useful when you change only one part:

| Script                          | Stage | Main outputs                                                        |
|---------------------------------|-------|---------------------------------------------------------------------|
| `scripts/01_prepare_data.py`    | data  | `data/processed/{train,val,test}.parquet`, `reports/data_audit.md`  |
| `scripts/02_simulate_attacks.py`| simulation | `data/processed/*_attacked.parquet`, `reports/attack_log.csv`  |
| `scripts/03_build_features.py`  | features | `data/features/*.parquet`, `models/feature_builder.joblib`       |
| `scripts/04_train_models.py`    | training | `models/stage1/*.joblib`, `models/stage2/*.joblib`, `reports/training_summary.csv` |
| `scripts/05_evaluate.py`        | evaluation | `reports/results_summary.md`, `reports/results_*.csv`, `reports/figures/*.png` |
| `scripts/06_compare_versions.py`| v1 vs v2 | `reports/ablation_validation.csv`, `reports/robustness_seeds.csv` (about 6 min) |
| `scripts/07_stress_tests.py`    | phase 3: harder attacks | `reports/stress/` (frozen v2 models, about 10 min) |
| `scripts/09_lstm.py`            | phase 3: LSTM autoencoder | `reports/lstm/`, `models/extra/lstm_autoencoder.joblib` (about 10 min) |
| `scripts/10_alerts.py`          | phase 3: incidents, clues, alarm budget | `reports/alerts/` (needs 07 first) |

`reports/results_summary.md` holds the tables ready to paste into the report.

### The dataset file

`data/` is excluded from Git, so the dataset is not pushed to GitHub. If `data/raw/Greenhouse-1.xlsx` is
missing (for example after a fresh `git clone`), download it from Zenodo into `data/raw/`. The column mapping
for this file is already set in `config.yaml > data > columns`. For another file, set the columns back to `auto`
or write the exact names.

### On Kaggle

1. Push this folder to GitHub, or upload it as a Kaggle dataset.
2. In a notebook: `!git clone https://github.com/<you>/agri-iot-anomaly.git` then `%cd agri-iot-anomaly`.
3. Add the Zenodo dataset as a Kaggle input, and set `paths.raw_file` in `config.yaml` to
   `/kaggle/input/<name>/Greenhouse-1.xlsx`.
4. Follow `notebooks/01_quickstart.ipynb`. Kaggle already has most packages; `pip install -r requirements.txt`
   adds the rest. The dashboard has to be run on your own computer, because Kaggle does not serve Streamlit.

---

## Project structure

```
agri-iot-anomaly/
├── config.yaml              every path and parameter (seed, scenarios, windows, models, threshold)
├── requirements.txt
├── src/agri_anomaly/
│   ├── data.py              load, audit, clean, resample, split
│   ├── synthetic.py         synthetic greenhouse data (for testing without the dataset)
│   ├── attacks.py           7 scenarios → 3 categories, event log = ground truth
│   ├── features.py          causal, relative features (own history + cross-sensor coherence)
│   ├── models/
│   │   ├── base.py          common interface fit / score / predict
│   │   ├── classical.py     z-score baseline, Isolation Forest, One-Class SVM, RF, XGBoost, stage-2 classifier
│   │   └── deep.py          dense autoencoder, LSTM autoencoder (PyTorch)
│   ├── evaluate.py          thresholds, metrics, per scenario, stage 2, end to end
│   ├── stress.py            phase 3: harder attacks (coordinated, dew-point preserving, radio, stealthy drift)
│   ├── alerts.py            phase 3: incidents, plain-word clues, alarm budget, second line
│   ├── plots.py             figures for the report
│   └── pipeline.py          the 5 stages chained (used by scripts, notebook, dashboard)
├── scripts/                 01 … 10 + run_all.py
├── app/streamlit_app.py     dashboard
├── notebooks/01_quickstart.ipynb
├── tests/                   pytest
├── data/{raw,processed,features}/
├── models/                  saved models
└── reports/                 audit, results tables, figures
```

---

## Results on the real data (v2, reference run, seed 42, test split 17 June to 3 July 2020)

Full tables: `reports/results_summary.md`. Figures: `reports/figures/`. v1 = first report (Nov 2026);
v2 = after the professors' feedback (Dec 2026): virtual sensor + dew point, compact feature set for the
unsupervised models, settings tuned on validation (see "What changed in v2" below).

| Stage-1 detector  | Type         | F1 v1 | F1 v2 | PR-AUC v2 | False alarms per day (27 sensors) v1 → v2 |
|-------------------|--------------|-------|-------|-----------|-------------------------------------------|
| XGBoost           | supervised   | 0.80  | **0.81** | 0.87   | 73 → 69     |
| Random Forest     | supervised   | 0.81  | 0.79  | 0.86      | 56 → 88     |
| Isolation Forest  | unsupervised | 0.36  | **0.70** | 0.74   | 662 → 138   |
| One-Class SVM     | unsupervised | 0.55  | **0.63** | 0.67   | 224 → 224   |
| z-score rule      | rule         | 0.58  | 0.58  | 0.62      | 104 → 104 (unchanged reference) |
| Autoencoder       | unsupervised | 0.55  | 0.52  | 0.49      | 171 → 348   |

* Over three different placements of the simulated attacks (`scripts/06_compare_versions.py`), the best
  unsupervised detector goes from F1 0.57 to **0.72 ± 0.02** (Isolation Forest 0.37 → 0.72, One-Class SVM 0.55 → 0.64).
  The gap with the supervised models shrinks from 0.25 to about 0.09.
* Every unsupervised model now raises at least one alert on 92–100 % of the attacks of every scenario. This
  measure is lenient: with 1–2 % false alarms, a long event often contains one alert by chance (phase 3 below).
* End to end on 4 classes with the best unsupervised detector in front: macro F1 0.67 → 0.72; falsification
  F1 0.36 → 0.51.
* The autoencoder did not benefit: it ranks attacks slightly better (PR-AUC up) but raises more false alarms.

### What changed in v2

| Change | Why | Kept? |
|---|---|---|
| **Virtual sensor**: each sensor predicted from its 5 most similar sensors (median of their predictions), gap standardised per sensor and per 3-hour slot | Compares each sensor with its real "twins" instead of the median of all 27 | yes |
| **Dew point** virtual sensor (from temperature + humidity) | Water vapour is nearly uniform in a mixed greenhouse, so an attack on either variable breaks it: single best clue (PR-AUC 0.80 on validation) | yes |
| **Compact feature set** for unsupervised models (virtual-sensor gaps + own dynamics, 18 features) | Radio and time-of-day features carried no signal for the simulated attacks and only added noise | yes |
| **Tuned settings** (Isolation Forest 4,096 samples per tree; One-Class SVM nu 0.05, gamma 0.02; autoencoder 32-16-4) | Chosen on validation only | yes |
| Per-sensor scaling of the other features | Tested: lowered the autoencoder | no |
| Score smoothing over past readings | Tested (1, 3, 6, 12 readings): no gain | no (option kept, off) |
| Ensemble of the unsupervised models | Tested: no better than Isolation Forest alone | no |

Every choice was made on the validation period; the test period was used once for the final numbers.
`reports/ablation_validation.csv` shows the effect of each step.

---

## Phase 3 (December 2026): harder attacks, LSTM autoencoder, usable alerts

Run after the v2 pipeline (`rebuild_models.bat` or `scripts/run_all.py`): double-click `run_phase3.bat`, or run
`scripts/07_stress_tests.py`, `scripts/09_lstm.py` and `scripts/10_alerts.py`. The v2 models are not retrained.

* **Stress tests** (`reports/stress/`): five harder scenarios scored by the frozen v2 models. Isolation Forest
  keeps catching dew-point-preserving attacks and spoofed radio nodes, but the virtual sensor breaks when 3 or more
  of its 5 neighbours are falsified together (share of attacked readings flagged 0.85 → 0.06). A drift of 0.25 std
  over 12–48 h is barely above chance. XGBoost leans on the dew-point clue and loses half its detections when an
  attacker keeps the dew point constant.
* **Measuring detection honestly**: an event now counts as detected with at least 3 alerts in a row (15 min);
  the same windows on clean data give the chance level.
* **Second line** (option, `alerts.second_line_zscore`): also alert when the z-score rule, which compares each
  sensor with the median of all sensors, passes a strict threshold chosen on validation. With 3 colluding
  neighbours, readings flagged go from 0.06 to 0.53; on the ordinary attacks it costs F1 0.698 → 0.681.
* **LSTM autoencoder** (`reports/lstm/`): best setting on validation (4-hour window, error of the current reading)
  reaches F1 0.52 on test, like the dense autoencoder, with fewer false alarms but slower detection. Not kept.
* **Incidents and clues** (`reports/alerts/`, dashboard): alerts less than 30 min apart form one incident, shown
  from 2 alerts (chosen on validation). Each incident lists its main clues in plain words (SHAP values for
  XGBoost). With Isolation Forest, false incidents fall from 22.7 to 12.0 per day on test; an alarm budget of
  1 false alarm per sensor and per day gives 1.5 false incidents per day and still covers 95 % of the attacks.

