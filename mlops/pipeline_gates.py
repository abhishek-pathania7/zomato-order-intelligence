"""Three release gates. Exit status 0 = all passed, 1 = a gate failed.  python mlops/pipeline_gates.py [--train PATH]"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.features import CATEGORICAL, NUMERIC, build_features  # noqa: E402

TARGET = "cancelled"
MIN_MINORITY_SHARE = 0.05      # configurable: a naturally rare event may need a lower value
EXPECTED_FEATURES = len(NUMERIC) + len(CATEGORICAL)


def data_quality_gate(train_path, min_minority=MIN_MINORITY_SHARE):
    reasons = []
    train = pd.read_csv(train_path)
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    freq = train["restaurant_id"].value_counts().to_dict()
    feats = build_features(train, freq)
    transformed = cancel[:-1].transform(train)
    if np.isnan(np.asarray(transformed, dtype=float)).sum() > 0:
        reasons.append("missing values remain after the pipeline's imputation")
    if feats.shape[1] != EXPECTED_FEATURES:
        reasons.append(f"feature count {feats.shape[1]} instead of {EXPECTED_FEATURES}")
    if not set(train[TARGET].unique()) == {0, 1}:
        reasons.append("cancelled is not a binary target")
    constant = [c for c in feats.columns if feats[c].nunique(dropna=True) <= 1]
    if constant:
        reasons.append(f"constant feature(s): {constant}")
    share = float(min(train[TARGET].mean(), 1 - train[TARGET].mean()))
    if share < min_minority:
        reasons.append(f"minority-class share {share:.3f} is below {min_minority}")
    return not reasons, reasons or [f"all checks passed (minority share {share:.3f}, {feats.shape[1]} features)"]


def model_gate():
    reasons = []
    train, test = pd.read_csv(ROOT / "data" / "train.csv"), pd.read_csv(ROOT / "data" / "test.csv")
    eta, cancel = joblib.load(ROOT / "models" / "eta_pipeline.joblib"), joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    baseline = float(np.sqrt(np.mean((test["delivery_time_min"] - train["delivery_time_min"].mean()) ** 2)))
    rmse = float(np.sqrt(np.mean((test["delivery_time_min"] - eta.predict(test)) ** 2)))
    if rmse > 0.7 * baseline:
        reasons.append(f"ETA RMSE {rmse:.2f} is not 30 percent below the baseline {baseline:.2f}")
    prob = cancel.predict_proba(test)[:, 1]
    pr_auc, rate = float(average_precision_score(test[TARGET], prob)), float(test[TARGET].mean())
    if pr_auc < 2 * rate:
        reasons.append(f"PR-AUC {pr_auc:.3f} is below twice the positive rate {rate:.3f}")
    if np.isnan(prob).any():
        reasons.append("predicted probabilities contain NaN")
    return not reasons, reasons or [f"ETA RMSE {rmse:.2f} vs baseline {baseline:.2f}; PR-AUC {pr_auc:.3f} vs positive rate {rate:.3f}; no NaN"]


def output_gate():
    reasons = []
    test = pd.read_csv(ROOT / "data" / "test.csv")
    eta, cancel = joblib.load(ROOT / "models" / "eta_pipeline.joblib"), joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    threshold = json.load(open(ROOT / "models" / "cancel_threshold.json"))["threshold"]
    labels = (cancel.predict_proba(test)[:, 1] >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append("cancel-risk labels are not only 0 or 1")
    if not (eta.predict(test) > 0).all():
        reasons.append("some ETA predictions are not positive")
    return not reasons, reasons or ["labels are 0/1 and all ETA predictions are positive"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=str(ROOT / "data" / "train.csv"))
    args = parser.parse_args()
    failed = False
    for name, result in [("data-quality gate", data_quality_gate(args.train)), ("model gate", model_gate()),
                         ("output gate", output_gate())]:
        ok, reasons = result
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
        for r in reasons:
            print(f"   - {r}")
        failed = failed or not ok
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
