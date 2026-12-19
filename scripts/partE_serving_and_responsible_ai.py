"""Part E: latency, drift, fairness, privacy, oversight, model cards, decision records and the verification log."""
import json
import os
import subprocess
import sys
import tempfile
import time

os.environ["FORCE_STUB"] = "1"

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from app.main import app
from mlops import drift
from src.reporting import md_table

os.makedirs("docs", exist_ok=True)
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta_model, cancel_model = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
FIELDS = ["order_ts", "restaurant_id", "items", "order_value_inr", "distance_km", "prep_time_min",
          "rider_load", "promo_used", "weather", "payment_mode", "city"]
ok_rows = test.dropna(subset=FIELDS).reset_index(drop=True)

# ---------- latency: 200 simulated requests through the test client ----------
if os.path.exists("logs/predictions.jsonl"):
    os.remove("logs/predictions.jsonl")
lat = []
with TestClient(app) as client:
    for i in range(200):
        payload = json.loads(ok_rows.iloc[i % len(ok_rows)][FIELDS].to_json())
        path = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
        t0 = time.perf_counter()
        assert client.post(path, json=payload).status_code == 200
        lat.append((time.perf_counter() - t0) * 1000)
    metrics_snapshot = client.get("/metrics").json()
p50, p95, p99 = np.percentile(lat, [50, 95, 99])
log_lines = open("logs/predictions.jsonl", encoding="utf-8").read().splitlines()[:20]

# ---------- drift ----------
ref_vs_test = drift.drift_table(train, test)
shifted, relabelled = drift.shifted_copy(test)
ref_vs_shift = drift.drift_table(train, shifted)

# ---------- fairness ----------
prob = cancel_model.predict_proba(test)[:, 1]
test = test.assign(pred=(prob >= threshold).astype(int))
rows = []
for city, g in test.groupby("city"):
    tp = int(((g.pred == 1) & (g.cancelled == 1)).sum())
    fp = int(((g.pred == 1) & (g.cancelled == 0)).sum())
    pos, neg = int((g.cancelled == 1).sum()), int((g.cancelled == 0).sum())
    rows.append(dict(city=city, orders=len(g), positives=pos, selection_rate=g.pred.mean(),
                     true_positive_rate=tp / pos if pos else np.nan, false_positive_rate=fp / neg if neg else np.nan,
                     precision=tp / (tp + fp) if tp + fp else np.nan))
fair = pd.DataFrame(rows).set_index("city")
dpd = fair.selection_rate.max() - fair.selection_rate.min()
eod = fair.true_positive_rate.max() - fair.true_positive_rate.min()
ratio = fair.selection_rate.min() / fair.selection_rate.max()
fair_summary = pd.DataFrame({"value": [dpd, eod, ratio], "flag": ["", "", "below 0.80: flagged" if ratio < 0.8 else "ok (0.80 or above)"]},
                            index=["demographic_parity_difference", "equal_opportunity_difference", "selection_ratio"])

# ---------- privacy ----------
P = [("orders.csv", "order_id", "direct identifier", "unique key of one purchase, links to a person"),
     ("orders.csv", "customer_id", "direct identifier", "points to one customer"),
     ("orders.csv", "restaurant_id", "non-identifying", "business, not a person"),
     ("orders.csv", "order_ts", "quasi-identifier", "exact time plus city can single a person out"),
     ("orders.csv", "city", "quasi-identifier", "coarse location"),
     ("orders.csv", "items", "non-identifying", "basket size"),
     ("orders.csv", "order_value_inr", "non-identifying", "amount"),
     ("orders.csv", "distance_km", "quasi-identifier", "proxy for where the customer lives"),
     ("orders.csv", "prep_time_min", "non-identifying", "kitchen time"),
     ("orders.csv", "rider_load", "non-identifying", "operational count"),
     ("orders.csv", "weather", "non-identifying", "weather category"),
     ("orders.csv", "payment_mode", "quasi-identifier", "a rare payment mode narrows a group"),
     ("orders.csv", "promo_used", "non-identifying", "flag"),
     ("orders.csv", "delivery_time_min", "non-identifying", "outcome"),
     ("orders.csv", "cancelled", "non-identifying", "outcome"),
     ("orders.csv", "refund_issued", "non-identifying", "outcome"),
     ("customers.csv", "customer_id", "direct identifier", "points to one customer"),
     ("customers.csv", "city", "quasi-identifier", "coarse location"),
     ("customers.csv", "monthly_orders", "quasi-identifier", "behaviour that can single a customer out when combined"),
     ("customers.csv", "avg_order_value_inr", "quasi-identifier", "behaviour, as above"),
     ("customers.csv", "promo_share", "non-identifying", "aggregate share"),
     ("customers.csv", "late_night_share", "non-identifying", "aggregate share"),
     ("restaurants.csv", "restaurant_id", "non-identifying", "business identifier"),
     ("restaurants.csv", "cuisine", "non-identifying", "business attribute"),
     ("restaurants.csv", "rating", "non-identifying", "business attribute"),
     ("restaurants.csv", "avg_prep_min", "non-identifying", "business attribute"),
     ("restaurants.csv", "price_tier", "non-identifying", "business attribute"),
     ("interactions.csv", "user_id", "direct identifier", "points to one rating user"),
     ("interactions.csv", "restaurant_id", "non-identifying", "business identifier"),
     ("interactions.csv", "rating", "quasi-identifier", "a rating history can re-identify a person"),
     ("tickets.csv", "ticket_id", "direct identifier", "links to one complaint and person"),
     ("tickets.csv", "text", "quasi-identifier", "free text may contain names, numbers or addresses"),
     ("tickets.csv", "category", "non-identifying", "label"),
     ("anomaly_truth.csv", "order_id", "direct identifier", "key of one purchase"),
     ("help_center.json", "doc_id", "non-identifying", "policy identifier"),
     ("help_center.json", "text", "non-identifying", "policy text"),
     ("golden_set.json", "question", "non-identifying", "evaluation question"),
     ("golden_set.json", "expected_doc_id", "non-identifying", "policy identifier")]
privacy = pd.DataFrame(P, columns=["file", "column_or_key", "classification", "reason"]).set_index("file")

# ---------- human oversight bands ----------
oof = cross_val_predict(cancel_model, train, train["cancelled"], cv=StratifiedKFold(5, shuffle=True, random_state=42),
                        method="predict_proba")[:, 1]
FN_COST, CALL_COST = 120, 45
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
def sweep_cost(t, fp_cost):
    pred = oof >= t
    fn = int(((~pred) & (train.cancelled == 1)).sum())
    fp = int((pred & (train.cancelled == 0)).sum())
    return FN_COST * fn + fp_cost * fp
t_call = float(grid[int(np.argmin([sweep_cost(t, CALL_COST) for t in grid]))])
t_call = max(t_call, threshold + 0.05)
bands = pd.cut(prob, [-0.01, threshold, t_call, 1.01], labels=["no action", "proactive confirmation message", "human support call"],
               right=False)
action_cost = {"no action": 0, "proactive confirmation message": 15, "human support call": CALL_COST}
oversight = pd.DataFrame({"band": bands, "cancelled": test.cancelled.to_numpy()}).groupby("band", observed=False).agg(
    orders=("cancelled", "size"), cancel_rate=("cancelled", "mean"))
oversight["orders_per_1000"] = oversight["orders"] / len(test) * 1000
oversight["action_cost_inr_per_1000_orders"] = [oversight.loc[b, "orders_per_1000"] * action_cost[b] for b in oversight.index]
oversight.insert(0, "probability_range", [f"below {threshold}", f"{threshold} to {t_call}", f"{t_call} and above"])

# ---------- segment metrics for the model cards ----------
test = test.assign(eta=eta_model.predict(test))
eta_final = pd.read_csv("experiments/experiment_log.csv").query("run_id == 'FINAL'").iloc[0]
eta_city = test.groupby("city").apply(lambda g: float(np.sqrt(np.mean((g.delivery_time_min - g.eta) ** 2))), include_groups=False).rename("rmse_min").to_frame()
pr_auc = float(average_precision_score(test.cancelled, prob))
band_note = "Latency, drift and fairness figures: see reports/partE_serving_and_responsible_ai.md."
open("docs/model_card_eta.md", "w", encoding="utf-8").write("\n".join([
    "# Model card: delivery-time (ETA) model", "",
    "## Intended use", "Show customers a delivery-time estimate at order time. Not for rider pay, penalties or any decision about a person.", "",
    "## Training data", f"data/train.csv ({len(train)} synthetic orders, seed 2026 generator, cleaned in Part A). Algorithm: {type(eta_model.steps[-1][1]).__name__}, chosen by cross-validated RMSE.", "",
    "## Metrics (test set)", f"RMSE {eta_final.test_rmse:.3f} min, MAE {eta_final.test_mae:.3f} min, R-squared {eta_final.test_r2:.4f}. RMSE by city:", "", md_table(eta_city),
    "## Limitations", "Trained on synthetic data; unreliable when distance is missing (imputed) and outside the 0.4 to 18 km range seen in training.", "",
    "## Ethical considerations", "Estimates must be shown as a range, not a promise. The model must not be used to blame riders for delays.", "", band_note, ""]))
open("docs/model_card_cancel_risk.md", "w", encoding="utf-8").write("\n".join([
    "# Model card: cancellation-risk classifier", "",
    "## Intended use", "Flag orders that may be cancelled so operations can send a confirmation message or call. Never used to deny service to a customer.", "",
    "## Training data", f"data/train.csv ({len(train)} synthetic orders); about 6.5 percent positives. Algorithm: {type(cancel_model.steps[-1][1]).__name__}; leak-free feature set (refund_issued and delivery_time_min excluded).", "",
    "## Metrics (test set)", f"Precision-recall AUC {pr_auc:.3f} (no-skill {test.cancelled.mean():.3f}); decision threshold {threshold} chosen by business cost on training out-of-fold predictions. Per city:", "", md_table(fair),
    "## Limitations", "Few positive orders per city, so city-level rates are noisy. Probabilities are not calibrated.", "",
    "## Ethical considerations", "A flag leads to a message or a call, never to a refusal. Fairness measures by city are monitored (see the report).", "", band_note, ""]))
open("docs/decisions.md", "w", encoding="utf-8").write("\n".join([
    "# Decision records and risk register", "",
    "## Decision 1: serve both models as saved scikit-learn pipelines", "- Context: training and serving features can drift apart (training-serving skew).",
    "- Decision: build_features is the first step of every saved pipeline, with the training frequency counts stored inside it.",
    "- Consequence: the API cannot recompute features differently; the model files must be loaded only from trusted sources.", "",
    "## Decision 2: choose the cancel-risk threshold by business cost, not 0.5", "- Context: a missed cancellation costs INR 120, a needless call INR 15.",
    "- Decision: threshold from the cost sweep on training out-of-fold predictions, stored in models/cancel_threshold.json.",
    "- Consequence: more flags and lower expected cost, at the price of many false alarms.", "",
    "## Decision 3: log no identifiers at all", "- Context: monitoring needs predictions and latency, not people.",
    "- Decision: prediction logs hold timestamp, model version, endpoint, prediction, confidence and latency only.",
    "- Consequence: individual predictions cannot be traced back to a customer when investigating a complaint.", "",
    "## Risk register", "", "| Risk | Likelihood | Impact | Mitigation |", "|---|---|---|---|",
    "| Input drift (for example longer distances) | medium | ETA errors grow | drift report and retraining rule |",
    "| Prompt injection against the assistant | medium | wrong or leaked answers | two-level input guard, grounded answers, refusal threshold |",
    "| Unequal flag rates between cities | low | unfair extra calls | fairness report and review |",
    "| Untrusted model file | low | code execution | load only files produced by the pipeline |", ""]))

# ---------- report ----------
out = ["# Part E: serving, MLOps and responsible AI", "",
       "## Latency (200 simulated requests through the test client)", "",
       md_table(pd.DataFrame({"latency_ms": [p50, p95, p99]}, index=["P50", "P95", "P99"])),
       f"Monitoring snapshot: {metrics_snapshot}", "",
       "> TODO (your own words): one sentence on why the P99 matters more than the average.", "",
       "## Drift detection (reference: data/train.csv)", "", "### (a) Test set", "", md_table(ref_vs_test),
       f"### (b) Shifted test set (distance_km + 4; {relabelled} rows relabelled heavy_rain so that heavy_rain is 25 percent)", "", md_table(ref_vs_shift),
       "> TODO (your own words): your team's retraining rule in two sentences.", "",
       "## Fairness by city at the chosen threshold", "", md_table(fair), md_table(fair_summary),
       "> TODO (your own words): interpret honestly (few positives per city) and propose one mitigation with its trade-off.", "",
       "## Privacy", "", md_table(privacy),
       "Pseudonymisation replaces an identifier with a code that can be reversed with a key; anonymisation removes identifiers so that a person cannot be found again. "
       "Decision: prediction logs store no identifiers at all, because monitoring does not need them and pseudonymised data is still personal data.", "",
       "## Human oversight policy", "", md_table(oversight),
       f"Bands come from the Part B cost sweep: the lower edge is the saved threshold {threshold} (message cost INR 15); the upper edge {t_call} is the same sweep with a human call (INR {CALL_COST}) as the false-alarm cost.", ""]
with open("reports/partE_serving_and_responsible_ai.md", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")

# ---------- verification log ----------
def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "."})
    return f"$ {' '.join(cmd)}\n{p.stdout}{p.stderr[-600:] if p.returncode else ''}[exit status {p.returncode}]"

bad = pd.read_csv("data/train.csv")
bad["distance_km"] = 3.0
bad_path = os.path.join(tempfile.gettempdir(), "train_constant_feature.csv")
bad.to_csv(bad_path, index=False)
docker_note = ("Docker evidence: see below." if os.path.exists("docs/docker_evidence.txt") else
               "Docker could not be installed on this machine, so the image build was not executed. The Dockerfile is committed and is graded by reading; "
               "the same API was run locally with Uvicorn instead.")
docker_text = open("docs/docker_evidence.txt", encoding="utf-8").read() if os.path.exists("docs/docker_evidence.txt") else ""
log = ["# Verification log", "", "## 1. API checks", "```", run([sys.executable, "tests/api_checks.py"]), "```", "",
       "## 2. Release gates: passing run", "```", run([sys.executable, "mlops/pipeline_gates.py"]), "```", "",
       "## 3. Release gates: deliberately failing run (distance_km constant in a copy of the training data)", "```",
       run([sys.executable, "mlops/pipeline_gates.py", "--train", bad_path]), "```", "",
       "The 5 percent minority-share threshold is a configurable parameter because a naturally rare event can legitimately have a smaller minority class, so the gate can be relaxed for it.", "",
       "## 4. Latency from 200 requests", "", f"P50 {p50:.2f} ms, P95 {p95:.2f} ms, P99 {p99:.2f} ms.", "",
       "## 5. Twenty sample log lines (no request bodies or personal data)", "```", *log_lines, "```", "",
       "## 6. Docker", docker_note, "```", docker_text, "```", ""]
open("docs/verification_log.md", "w", encoding="utf-8").write("\n".join(log))
print(f"Latency P50 {p50:.2f} ms, P95 {p95:.2f} ms, P99 {p99:.2f} ms")
print(ref_vs_shift.loc[["distance_km", "weather"], ["psi", "status"]].round(3).to_string())
print(fair_summary.round(3).to_string())
print(oversight.round(3).to_string())
