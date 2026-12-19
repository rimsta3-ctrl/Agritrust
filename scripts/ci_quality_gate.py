"""Quality gate for continuous integration: fail if the detection scores drop below a floor.

Reads the stage-1 and end-to-end results written by the pipeline (scripts/run_all.py) and
checks three numbers on the test split:
  * F1 of the best unsupervised detector (the one used without attack labels),
  * F1 of the best supervised detector,
  * macro F1 of the best end-to-end chain (normal / outlier / fault / falsification).
A code change that silently breaks a feature or a model makes one of them collapse, so the
GitHub Actions run turns red instead of the bug going unnoticed.

The floors are set well below the scores of the CI run on synthetic data (config_ci.yaml)
so that normal randomness never fails the build.

When run inside GitHub Actions, the result table and the results summary are also written
to the job summary page ($GITHUB_STEP_SUMMARY).
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install

from agri_anomaly.config import load_config, resolve_path  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to the config used for the run (default: config.yaml)")
    ap.add_argument("--min-unsupervised-f1", type=float, default=0.55)
    ap.add_argument("--min-supervised-f1", type=float, default=0.65)
    ap.add_argument("--min-end-to-end-macro-f1", type=float, default=0.50)
    args = ap.parse_args()

    reports = resolve_path(load_config(args.config), "reports")
    stage1 = pd.read_csv(reports / "results_stage1.csv")
    e2e = pd.read_csv(reports / "results_end_to_end.csv")

    def best(kind: str) -> tuple[str, float]:
        rows = stage1[stage1["kind"] == kind]
        top = rows.loc[rows["f1"].idxmax()]
        return str(top["model"]), float(top["f1"])

    unsup_model, unsup_f1 = best("unsupervised")
    sup_model, sup_f1 = best("supervised")
    e2e_top = e2e.loc[e2e["macro_f1"].idxmax()]
    checks = [
        ("Best unsupervised detector F1", unsup_model, unsup_f1, args.min_unsupervised_f1),
        ("Best supervised detector F1", sup_model, sup_f1, args.min_supervised_f1),
        ("Best end-to-end macro F1", f"{e2e_top['stage1']} + {e2e_top['stage2']}",
         float(e2e_top["macro_f1"]), args.min_end_to_end_macro_f1),
    ]

    lines = ["## Quality gate", "", "| Check | Model | Score | Minimum | Result |", "|---|---|---:|---:|:---:|"]
    failed = False
    for name, model, score, floor in checks:
        ok = score >= floor
        failed |= not ok
        lines.append(f"| {name} | {model} | {score:.3f} | {floor:.2f} | {'pass' if ok else 'FAIL'} |")
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {model} = {score:.3f} (minimum {floor:.2f})")

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        results_md = reports / "results_summary.md"
        extra = ["", results_md.read_text(encoding="utf-8")] if results_md.exists() else []
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write("\n".join(lines + extra) + "\n")

    sys.exit(1 if failed else 0)
