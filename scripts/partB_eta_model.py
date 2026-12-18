"""Part B, Stage 1: delivery-time (ETA) regression model."""
import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import CATEGORICAL, NUMERIC, TARGET, eta_validation_split, make_pipeline, rmse
from src.reporting import md_table

for folder in ["experiments", "models", "reports"]:
    os.makedirs(folder, exist_ok=True)


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
X, y = train.drop(columns=[TARGET]), train[TARGET]
X_te, y_te = test.drop(columns=[TARGET]), test[TARGET]
freq_counts = train["restaurant_id"].value_counts().to_dict()
data_version = sha256_of("data/train.csv")
tr80, val20 = eta_validation_split(train)
X80, y80 = tr80.drop(columns=[TARGET]), tr80[TARGET]
Xv, yv = val20.drop(columns=[TARGET]), val20[TARGET]
cv = KFold(n_splits=5, shuffle=True, random_state=42)
SCORING = "neg_root_mean_squared_error"


def pipe(model, drop_first=True):
    return make_pipeline(model, freq_counts, drop_first)


# ---- experiment log helpers ----
log, candidates = [], {}


def add_run(name, params, cv_mean, cv_std, estimator, notes=""):
    fitted = clone(estimator).fit(X80, y80)
    val = rmse(yv, fitted.predict(Xv))
    run_id = f"R{len(log) + 1:02d}"
    log.append(dict(run_id=run_id, model=name, data_version=data_version,
                    params_json=json.dumps(params, default=str), cv_rmse_mean=cv_mean,
                    cv_rmse_std=cv_std, val_rmse=val, test_rmse="", test_mae="", test_r2="", notes=notes))
    candidates[run_id] = (estimator, val, cv_mean, cv_std, name)


def log_search(name, search, base, notes):
    res = search.cv_results_
    for i, params in enumerate(res["params"]):
        est = clone(base).set_params(**params)
        add_run(name, params, -res["mean_test_score"][i], res["std_test_score"][i], est, notes)


# ---- task 1: baseline ----
baseline_rmse = rmse(y_te, np.full(len(y_te), y.mean()))
target_rmse = 0.7 * baseline_rmse

# ---- task 2: rank check and leakage register ----
lin = pipe(LinearRegression()).fit(X, y)
Xp = lin[:-1].transform(X)
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Xp)), Xp])))
print(f"Design matrix rank (with intercept): {rank} of {Xp.shape[1] + 1} columns")
leak = pd.DataFrame({
    "column": ["order_id", "customer_id", "restaurant_id", "order_ts", "delivery_time_min", "cancelled",
               "refund_issued", "is_value_outlier", "prep_time_min", "rider_load"],
    "decision": ["excluded", "excluded", "replaced by frequency count and restaurant columns",
                 "replaced by hour features", "excluded (the target)", "excluded", "excluded",
                 "excluded", "kept", "kept"],
    "reason": ["identifier, carries no information", "identifier", "raw id would be memorised",
               "raw text replaced by hour, peak flag and sine/cosine of hour",
               "it is the target", "outcome of the order, unknown when the estimate is shown",
               "recorded after the outcome", "flag built from the training set, not an order property",
               "WRITE YOUR OWN REASON: is it known when the estimate is shown?",
               "WRITE YOUR OWN REASON: is it known when the rider is assigned?"]}).set_index("column")

# ---- task 3: linear model and k-nearest neighbours ----
res = cross_validate(pipe(LinearRegression()), X, y, cv=cv, scoring=SCORING)
add_run("LinearRegression", {}, -res["test_score"].mean(), res["test_score"].std(), pipe(LinearRegression()), "plain linear model")
knn_rows = []
for k in range(3, 32, 2):
    s = cross_validate(pipe(KNeighborsRegressor(n_neighbors=k), False), X, y, cv=cv, scoring=SCORING)["test_score"]
    knn_rows.append((k, -s.mean(), s.std()))
knn_table = pd.DataFrame(knn_rows, columns=["k", "cv_rmse_mean", "cv_rmse_std"]).set_index("k")
best_k = int(knn_table["cv_rmse_mean"].idxmin())
add_run("KNN", {"k": best_k}, knn_table.loc[best_k, "cv_rmse_mean"], knn_table.loc[best_k, "cv_rmse_std"],
        pipe(KNeighborsRegressor(n_neighbors=best_k), False), "best k from the table")


def describe_features(fitted_pipe):
    """Names, baseline categories and numeric scales of the transformed columns."""
    prep = fitted_pipe.named_steps["prep"]
    names = list(prep.get_feature_names_out())
    scale = dict(zip(NUMERIC, prep.named_transformers_["num"].named_steps["scale"].scale_))
    cats = dict(zip(CATEGORICAL, prep.named_transformers_["cat"].named_steps["onehot"].categories_))
    return names, scale, cats


names, scale, cats = describe_features(lin)
coefs = pd.Series(lin.named_steps["model"].coef_, index=names)
top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
rows = []
for n, c in top.items():
    if n.startswith("num__"):
        col = n[5:]
        rows.append((n, c / scale[col], f"minutes per one unit of {col}"))
    else:
        col = next(cname for cname in CATEGORICAL if n[5:].startswith(cname + "_"))
        rows.append((n, c, f"minutes versus the baseline {col}={cats[col][0]}"))
top_table = pd.DataFrame(rows, columns=["feature", "minutes", "meaning"]).set_index("feature")

# ---- task 4: regularisation ----
reg = {}
grids = {"Ridge": (Ridge(), {"model__alpha": np.logspace(-3, 3, 10)}),
         "Lasso": (Lasso(max_iter=20000), {"model__alpha": np.logspace(-4, 1, 10)}),
         "ElasticNet": (ElasticNet(max_iter=20000), {"model__alpha": np.logspace(-4, 1, 8),
                                                      "model__l1_ratio": [0.2, 0.5, 0.8]})}
for name, (model, grid) in grids.items():
    gs = GridSearchCV(pipe(model), grid, cv=cv, scoring=SCORING).fit(X, y)
    i = gs.best_index_
    add_run(name, gs.best_params_, -gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i],
            pipe(model).set_params(**gs.best_params_), "best of a cross-validated grid")
    reg[name] = gs
lasso_best = reg["Lasso"].best_estimator_
lnames, _, _ = describe_features(lasso_best)
lcoef = lasso_best.named_steps["model"].coef_
zeroed = [n for n, c in zip(lnames, lcoef) if c == 0]

# ---- task 5: random forest (OOB) and XGBoost (early stopping) on the ETA validation split ----
rf = pipe(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True, n_jobs=-1,
                                random_state=42), False).fit(X80, y80)
rf_oob = rf.named_steps["model"].oob_score_
rf_val_r2 = r2_score(yv, rf.predict(Xv))
rf_test_r2 = r2_score(y_te, rf.predict(X_te))
Xv_t = rf[:-1].transform(Xv)
rf_names = list(rf.named_steps["prep"].get_feature_names_out())
impurity = pd.Series(rf.named_steps["model"].feature_importances_, index=rf_names).sort_values(ascending=False).head(5)
perm = permutation_importance(rf.named_steps["model"], Xv_t, yv, n_repeats=5, random_state=42,
                              scoring=SCORING, n_jobs=-1)
perm_top = pd.Series(perm.importances_mean, index=rf_names).sort_values(ascending=False).head(5)

xgb_pre = pipe(XGBRegressor(), False)[:-1].fit(X80)
xgb_es = XGBRegressor(n_estimators=1000, learning_rate=0.05, early_stopping_rounds=30, random_state=42, n_jobs=-1)
xgb_es.fit(xgb_pre.transform(X80), y80, eval_set=[(xgb_pre.transform(Xv), yv)], verbose=False)
best_iter = int(xgb_es.best_iteration)

# ---- task 6: tuning (grid search for the forest, randomised search for XGBoost) ----
rf_base = pipe(RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=42), False)
rf_grid = GridSearchCV(rf_base, {"model__max_depth": [8, 12, 16], "model__min_samples_leaf": [10, 20, 40]},
                       cv=cv, scoring=SCORING, refit=False).fit(X, y)
log_search("RandomForest", rf_grid, rf_base, "exhaustive grid search")
xgb_base = pipe(XGBRegressor(random_state=42, n_jobs=-1), False)
xgb_space = {"model__n_estimators": randint(100, 500), "model__max_depth": randint(3, 8),
             "model__learning_rate": loguniform(0.02, 0.2), "model__subsample": uniform(0.6, 0.4),
             "model__colsample_bytree": uniform(0.6, 0.4), "model__min_child_weight": randint(1, 10),
             "model__reg_lambda": loguniform(0.1, 10)}
xgb_search = RandomizedSearchCV(xgb_base, xgb_space, n_iter=20, cv=cv, scoring=SCORING,
                                refit=False, random_state=42).fit(X, y)
log_search("XGBoost", xgb_search, xgb_base, "randomised search, 20 configurations")

# choose using cross-validation only, then evaluate the test set once
chosen_id = min(candidates, key=lambda r: candidates[r][2])
est, val_rmse, cv_mean, cv_std, chosen_name = candidates[chosen_id]
final = clone(est).fit(X, y)
pred = final.predict(X_te)
test_rmse, test_mae, test_r2 = rmse(y_te, pred), float(mean_absolute_error(y_te, pred)), float(r2_score(y_te, pred))
log.append(dict(run_id="FINAL", model=chosen_name, data_version=data_version,
                params_json=log[int(chosen_id[1:]) - 1]["params_json"], cv_rmse_mean=cv_mean,
                cv_rmse_std=cv_std, val_rmse=val_rmse, test_rmse=test_rmse, test_mae=test_mae,
                test_r2=test_r2, notes=f"chosen configuration {chosen_id}, refit on the whole training set"))
log_df = pd.DataFrame(log)
log_df.to_csv("experiments/experiment_log.csv", index=False)
reduction = 100 * (1 - test_rmse / baseline_rmse)

# ---- task 7: residual and segment analysis ----
res_te = y_te - pred
seg = pd.DataFrame({"city": test["city"].to_numpy(), "dist": test["distance_km"].to_numpy(), "res": res_te.to_numpy()})
seg["band"] = pd.cut(seg["dist"], [0, 3, 6, np.inf], labels=["short (up to 3 km)", "medium (3 to 6 km)", "long (over 6 km)"])


def seg_table(group):
    return seg.groupby(group, observed=True)["res"].agg(
        rmse=lambda r: float(np.sqrt(np.mean(r ** 2))), residual_sd="std", orders="count")


by_city, by_band = seg_table("city"), seg_table("band")
miss = seg[seg["dist"].isna()]["res"]
missing_row = pd.DataFrame({"rmse": [float(np.sqrt(np.mean(miss ** 2)))], "residual_sd": [miss.std()],
                            "orders": [len(miss)]}, index=["distance missing"])

# ---- task 8: save the artefact ----
joblib.dump(final, "models/eta_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/eta_pipeline.joblib") / 1e6
model_hash = sha256_of("models/eta_pipeline.joblib")
check = joblib.load("models/eta_pipeline.joblib").predict(X_te.head(5))
assert size_mb < 25, "model file too large"

# ---- report ----
out = ["# Part B, Stage 1: delivery-time (ETA) model", "",
       "## 1. Problem framing", "",
       "- Target: delivery_time_min. Problem type: regression. Success metric: RMSE in minutes.",
       "- Baseline: predict the training-set mean for every order.",
       f"- Baseline test RMSE (reporting figure only): {baseline_rmse:.3f} minutes.",
       f"- Success criterion: final test RMSE at most {target_rmse:.3f} minutes (30 percent below the baseline).",
       f"- Result (from the FINAL row of the log): test RMSE {test_rmse:.3f}, a {reduction:.1f} percent reduction. "
       f"Target met: {test_rmse <= target_rmse}.", "",
       "## 2. Features, leakage register and design matrix", "",
       "Restaurant frequency counts use no target and were computed once on the whole training set; they are stored inside the pipeline.", "",
       f"Linear-family design matrix: rank {rank} for {Xp.shape[1] + 1} columns including the intercept (full rank: {rank == Xp.shape[1] + 1}).", "",
       md_table(leak),
       "## 3. Linear and k-nearest-neighbours models", "",
       "Cross-validated RMSE for each k (5-fold, shuffled, seed 42):", "", md_table(knn_table),
       f"Chosen k: {best_k}.", "", "Three largest linear coefficients:", "", md_table(top_table),
       "## 4. Regularisation", ""]
for name, gs in reg.items():
    out.append(f"- {name}: best parameters {gs.best_params_}, cross-validated RMSE {-gs.best_score_:.4f}")
out += ["", f"Lasso sets {len(zeroed)} coefficients exactly to zero: {zeroed}", "",
        "> TODO (your own words): why can Lasso set coefficients to zero while Ridge cannot?", "",
        "## 5. Tree ensembles", "",
        f"- Random forest out-of-bag R-squared: {rf_oob:.4f}",
        f"- Random forest R-squared on the ETA validation split: {rf_val_r2:.4f} (test R-squared, reporting only: {rf_test_r2:.4f})",
        f"- XGBoost best iteration with early stopping on the same validation split: {best_iter}", "",
        "Top five features, impurity-based importance:", "", md_table(impurity.rename("importance").to_frame()),
        "Top five features, permutation importance (RMSE increase on the validation split):", "",
        md_table(perm_top.rename("importance").to_frame()),
        "> TODO (your own words): one sentence on why the two rankings may disagree.", "",
        "## 6. Tuning and experiment log", "",
        f"Experiment log: experiments/experiment_log.csv with {len(log_df)} rows; data_version is the SHA-256 of data/train.csv: {data_version}.",
        f"Chosen configuration: {chosen_id} ({chosen_name}), picked by cross-validated RMSE only. "
        f"Final test RMSE {test_rmse:.3f}, MAE {test_mae:.3f}, R-squared {test_r2:.4f}.", "",
        "## 7. Residual and segment analysis (test set)", "",
        f"Residual mean {res_te.mean():.3f}, residual standard deviation {res_te.std():.3f}.", "",
        "RMSE by city:", "", md_table(by_city), "RMSE by distance band:", "", md_table(by_band),
        "Orders with missing distance (in no band):", "", md_table(missing_row),
        "> TODO (your own words): does the spread of errors grow with distance? How should the estimate be shown to customers?",
        "> TODO (your own words): a typical estimate is off by X minutes; two sentences on limitations and the least reliable segment.", "",
        "## 8. Saved model", "",
        f"- File: models/eta_pipeline.joblib, size {size_mb:.2f} MB.", f"- SHA-256: {model_hash}",
        f"- Test prediction on five rows worked: {np.round(check, 1).tolist()}",
        "- Never load a model file from an untrusted source: loading runs code stored in the file."]
with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")

print(f"Baseline test RMSE {baseline_rmse:.3f}; target {target_rmse:.3f}; final test RMSE {test_rmse:.3f} ({reduction:.1f}% lower)")
print(f"Chosen {chosen_id} ({chosen_name}); runs logged: {len(log_df)}; model size {size_mb:.2f} MB")
