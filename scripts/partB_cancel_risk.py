"""Part B, Stage 2: cancellation-risk classifier for a rare event."""
import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import make_pipeline
from src.reporting import md_table

os.makedirs("models", exist_ok=True)
FN_COST, FP_COST = 120, 15
TARGET = "cancelled"

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
X, y = train.drop(columns=[TARGET]), train[TARGET]
X_te, y_te = test.drop(columns=[TARGET]), test[TARGET]
freq_counts = train["restaurant_id"].value_counts().to_dict()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def pipe(model, drop_first=True):
    return make_pipeline(model, freq_counts, drop_first)


def metrics_at(y_true, prob, threshold):
    """Confusion matrix cells, precision, recall, F1 and cost per 1,000 orders."""
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    cost = (FN_COST * fn + FP_COST * fp) / len(y_true) * 1000
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), precision=precision,
                recall=recall, f1=f1, cost_inr_per_1000=cost)


# ---- task 9: framing and imbalance ----
dummy = DummyClassifier(strategy="most_frequent").fit(X, y)
dummy_acc = float((dummy.predict(X_te) == y_te).mean())
no_skill = float(y_te.mean())
counts = pd.DataFrame({"not_cancelled (0)": [int((y == 0).sum()), int((y_te == 0).sum())],
                       "cancelled (1)": [int((y == 1).sum()), int((y_te == 1).sum())],
                       "positive_rate": [float(y.mean()), float(y_te.mean())]}, index=["train", "test"])

# ---- task 10: leakage demonstration ----
prep_only = pipe(LogisticRegression()).fit(X, y)[:-1]
leak_tr = np.column_stack([prep_only.transform(X), train[["refund_issued", "delivery_time_min"]]])
leak_te = np.column_stack([prep_only.transform(X_te), test[["refund_issued", "delivery_time_min"]]])
scaler = StandardScaler().fit(leak_tr)
leak_model = LogisticRegression(max_iter=2000).fit(scaler.transform(leak_tr), y)
leak_auc = roc_auc_score(y_te, leak_model.predict_proba(scaler.transform(leak_te))[:, 1])
leak = pd.DataFrame({
    "column": ["order_id", "customer_id", "restaurant_id", "order_ts", "cancelled", "refund_issued",
               "delivery_time_min", "is_value_outlier", "prep_time_min", "rider_load"],
    "decision": ["excluded", "excluded", "replaced by frequency count", "replaced by hour features",
                 "excluded (the target)", "excluded", "excluded", "excluded", "kept", "kept"],
    "reason": ["identifier", "identifier", "raw id would be memorised", "replaced by hour features",
               "it is the target", "issued after a cancellation, so it nearly spells out the answer",
               "only known after delivery, and a cancelled order never gets delivered",
               "flag built from the training set", "WRITE YOUR OWN REASON (order-time availability)",
               "WRITE YOUR OWN REASON (order-time availability)"]}).set_index("column")

# ---- task 11: logistic regression at 0.5, hand-checked ----
lr = pipe(LogisticRegression(max_iter=1000)).fit(X, y)
prob_lr = lr.predict_proba(X_te)[:, 1]
m_lr = metrics_at(y_te, prob_lr, 0.5)
pred_lr = (prob_lr >= 0.5).astype(int)
assert np.isclose(m_lr["precision"], precision_score(y_te, pred_lr, zero_division=0))
assert np.isclose(m_lr["recall"], recall_score(y_te, pred_lr, zero_division=0))
assert np.isclose(m_lr["f1"], f1_score(y_te, pred_lr, zero_division=0))
print("Hand-computed precision, recall and F1 equal the library values.")
order = np.argsort(prob_lr)[::-1][[0, 10, 50, 200, 1000]]
five = pd.DataFrame({"test_row": order, "predicted_probability": prob_lr[order],
                     "class_prediction_at_0.5": pred_lr[order], "actual": y_te.to_numpy()[order]}).set_index("test_row")
lr_w = pipe(LogisticRegression(max_iter=1000, class_weight="balanced")).fit(X, y)
m_lrw = metrics_at(y_te, lr_w.predict_proba(X_te)[:, 1], 0.5)

# ---- task 12: five approaches inside the same stratified folds ----
spw = float((y == 0).sum() / (y == 1).sum())
base_lr = pipe(LogisticRegression(max_iter=1000, class_weight="balanced"))
smote_pipe = ImbPipeline(base_lr.steps[:-1] + [("smote", SMOTE(random_state=42)),
                                               ("model", LogisticRegression(max_iter=1000))])
approaches = {
    "a_logreg_default": pipe(LogisticRegression(max_iter=1000)),
    "b_logreg_class_weights": base_lr,
    "c_logreg_smote_in_folds": smote_pipe,
    "d_random_forest_class_weights": pipe(RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42), False),
    "e_xgboost_scale_pos_weight": pipe(XGBClassifier(
        scale_pos_weight=spw, n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, random_state=42, n_jobs=-1), False)}
scoring = {"precision": "precision", "recall": "recall", "f1": "f1",
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}
rows = []
for name, est in approaches.items():
    r = cross_validate(est, X, y, cv=cv, scoring=scoring)
    rows.append(dict(approach=name, precision=r["test_precision"].mean(), recall=r["test_recall"].mean(),
                     f1=r["test_f1"].mean(), pr_auc=r["test_pr_auc"].mean(),
                     pr_auc_fold_sd=r["test_pr_auc"].std(), roc_auc=r["test_roc_auc"].mean()))
cmp_table = pd.DataFrame(rows).set_index("approach")
best_name = cmp_table["pr_auc"].idxmax()
ranked = cmp_table.sort_values("pr_auc", ascending=False)
gap = ranked["pr_auc"].iloc[0] - ranked["pr_auc"].iloc[1]
near_tie = bool(gap < ranked["pr_auc_fold_sd"].iloc[0])
best_est = approaches[best_name]

# ---- task 13: decision tree and pruning ----
def tree_scores(tree_pipe):
    tree_pipe.fit(X, y)
    return (average_precision_score(y, tree_pipe.predict_proba(X)[:, 1]),
            average_precision_score(y_te, tree_pipe.predict_proba(X_te)[:, 1]))


deep = pipe(DecisionTreeClassifier(criterion="gini", random_state=42), False)
deep_tr, deep_te = tree_scores(deep)
pruned = pipe(DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=100, random_state=42), False)
pr_tr, pr_te = tree_scores(pruned)
p1 = float(y.mean())
root_gini = 1 - (p1 ** 2 + (1 - p1) ** 2)
assert abs(root_gini - deep.named_steps["model"].tree_.impurity[0]) < 1e-9
print(f"Hand-computed root Gini {root_gini:.6f} equals the library value.")
tree_names = list(pruned.named_steps["prep"].get_feature_names_out())
rules = export_text(pruned.named_steps["model"], feature_names=tree_names, max_depth=4)

# ---- task 14: threshold tuning by business cost (training out-of-fold only) ----
oof = cross_val_predict(clone(best_est), X, y, cv=cv, method="predict_proba")[:, 1]
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
sweep = pd.DataFrame([dict(threshold=t, **metrics_at(y, oof, t)) for t in grid])
best_t = float(sweep.loc[sweep["cost_inr_per_1000"].idxmin(), "threshold"])
final = clone(best_est).fit(X, y)
prob_te = final.predict_proba(X_te)[:, 1]
at_best, at_half = metrics_at(y_te, prob_te, best_t), metrics_at(y_te, prob_te, 0.5)
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": best_t, "fn_cost_inr": FN_COST, "fp_cost_inr": FP_COST,
               "chosen_on": "training out-of-fold probabilities"}, f, indent=1)
final_pr_auc = average_precision_score(y_te, prob_te)

# ---- task 15: SHAP on the tree-based model ----
xgb_pipe = clone(approaches["e_xgboost_scale_pos_weight"]).fit(X, y)
Xt_te = xgb_pipe[:-1].transform(X_te)
xgb_model = xgb_pipe.named_steps["model"]
explainer = shap.TreeExplainer(xgb_model)
sv = explainer.shap_values(Xt_te)
base_value = float(np.ravel(explainer.expected_value)[0])
margin = xgb_model.predict(Xt_te, output_margin=True)
xgb_prob = xgb_model.predict_proba(Xt_te)[:, 1]
global_top = pd.Series(np.abs(sv).mean(axis=0), index=tree_names).sort_values(ascending=False).head(5)
picks = {"highest risk": int(np.argmax(xgb_prob)),
         "near the median": int(np.argsort(xgb_prob)[len(xgb_prob) // 2]),
         "lowest risk": int(np.argmin(xgb_prob))}
shap_rows, sentences = [], []
for label, i in picks.items():
    assert abs(base_value + sv[i].sum() - margin[i]) < 1e-4, "SHAP additivity failed"
    order_i = np.argsort(np.abs(sv[i]))[::-1][:3]
    parts = ", ".join(f"{tree_names[j]} ({sv[i][j]:+.3f})" for j in order_i)
    shap_rows.append((label, i, base_value, float(margin[i]), float(xgb_prob[i]), parts))
    top_name = tree_names[order_i[0]]
    direction = "raises" if sv[i][order_i[0]] > 0 else "lowers"
    sentences.append(f"Order (test row {i}, {label}): risk {xgb_prob[i]:.1%}; the main driver is {top_name}, which {direction} the risk.")
print("SHAP additivity assertion passed for all three orders.")
shap_table = pd.DataFrame(shap_rows, columns=["order", "test_row", "base_value", "raw_margin",
                                              "probability", "top_three_contributions"]).set_index("order")

# ---- task 16: save the final pipeline ----
joblib.dump(final, "models/cancel_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/cancel_pipeline.joblib") / 1e6
assert size_mb < 25, "model file too large"
with open("models/cancel_pipeline.joblib", "rb") as f:
    model_hash = hashlib.sha256(f.read()).hexdigest()

# ---- report ----
cm = lambda d: f"[[{d['tn']}, {d['fp']}], [{d['fn']}, {d['tp']}]]"
out = ["# Part B, Stage 2: cancellation-risk classifier", "",
       "## 9. Framing and imbalance", "",
       "Positive class: cancelled = 1 (the rare event).", "", md_table(counts),
       f"- Accuracy of a never-cancelled dummy classifier on the test set: {dummy_acc:.4f}",
       f"- Precision-recall AUC of a no-skill classifier (the positive rate): {no_skill:.4f}", "",
       "> TODO (your own words): two sentences on why accuracy and ROC-AUC are poor headline metrics here and why precision-recall AUC is preferred.", "",
       "## 10. Leakage audit", "",
       f"Logistic regression with refund_issued and delivery_time_min added: test ROC-AUC {leak_auc:.4f} (reporting figure; far above any honest model).", "",
       "> TODO (your own words): why refund_issued and delivery_time_min are unavailable at order time.", "", md_table(leak),
       "## 11. Logistic regression", "",
       f"Default at 0.5: confusion matrix [[TN, FP], [FN, TP]] = {cm(m_lr)}, precision {m_lr['precision']:.4f}, recall {m_lr['recall']:.4f}, F1 {m_lr['f1']:.4f}.",
       "Precision, recall and F1 computed by hand from the confusion-matrix cells equal the library values (assertions passed).", "",
       "Class predictions versus predicted probabilities for five test orders:", "", md_table(five),
       f"With balanced class weights at 0.5: confusion matrix {cm(m_lrw)}, precision {m_lrw['precision']:.4f}, recall {m_lrw['recall']:.4f}, F1 {m_lrw['f1']:.4f}.", "",
       "## 12. Resampling inside the validation loop", "",
       "Stratified 5-fold cross-validation (shuffle=True, random_state=42), the same folds for every approach. "
       "SMOTE sits inside an imblearn Pipeline, so it only ever sees training folds.", "",
       md_table(cmp_table), f"Best by mean cross-validated precision-recall AUC: {best_name}.",
       f"Gap between the two best means: {gap:.4f}; fold standard deviation of the best: {ranked['pr_auc_fold_sd'].iloc[0]:.4f}; near-tie: {near_tie}.", "",
       "## 13. Decision tree and pruning", "",
       f"- Unpruned tree: train PR-AUC {deep_tr:.4f}, test PR-AUC {deep_te:.4f} (gap {deep_tr - deep_te:.4f}).",
       f"- Pruned tree (max_depth=4, min_samples_leaf=100): train PR-AUC {pr_tr:.4f}, test PR-AUC {pr_te:.4f} (gap {pr_tr - pr_te:.4f}).",
       f"- Root Gini impurity by hand {root_gini:.6f}; it equals the library value (assertion passed).", "",
       "Rules of the pruned tree:", "", "```", rules, "```", "",
       "## 14. Threshold chosen by business cost", "",
       f"Costs: a missed cancellation INR {FN_COST}, a needless flag INR {FP_COST}. Sweep 0.05 to 0.95 on training out-of-fold probabilities of {best_name}.",
       f"Chosen threshold: {best_t} (saved in models/cancel_threshold.json).", "",
       md_table(pd.DataFrame([dict(setting=f"chosen {best_t}", **at_best), dict(setting="default 0.5", **at_half)]).set_index("setting")),
       f"Test precision-recall AUC of the final model: {final_pr_auc:.4f}.", "",
       "## 15. SHAP explanation (XGBoost)", "",
       "Global importance, five features with the highest mean absolute SHAP value:", "",
       md_table(global_top.rename("mean_abs_shap").to_frame()),
       "Three test orders (base value plus the SHAP sum equals the raw margin to within 1e-4; assertions passed):", "",
       md_table(shap_table)] + sentences + [
       "", "> TODO (your own words): rewrite the three sentences above the way an operations manager would read them.", "",
       "## 16. Saved model", "",
       f"- models/cancel_pipeline.joblib ({size_mb:.2f} MB), SHA-256 {model_hash}",
       "- models/cancel_threshold.json"]
with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print(f"Best approach: {best_name}; threshold {best_t}; test cost at threshold {at_best['cost_inr_per_1000']:.0f} vs {at_half['cost_inr_per_1000']:.0f} at 0.5 (INR per 1,000 orders)")
