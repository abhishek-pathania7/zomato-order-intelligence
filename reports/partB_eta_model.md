# Part B, Stage 1: delivery-time (ETA) model

## 1. Problem framing

- Target: delivery_time_min. Problem type: regression. Success metric: RMSE in minutes.
- Baseline: predict the training-set mean for every order.
- Baseline test RMSE (reporting figure only): 14.750 minutes.
- Success criterion: final test RMSE at most 10.325 minutes (30 percent below the baseline).
- Result (from the FINAL row of the log): test RMSE 4.914, a 66.7 percent reduction. Target met: True.

## 2. Features, leakage register and design matrix

Restaurant frequency counts use no target and were computed once on the whole training set; they are stored inside the pipeline.

Linear-family design matrix: rank 32 for 32 columns including the intercept (full rank: True).

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier, carries no information |
| customer_id | excluded | identifier |
| restaurant_id | replaced by frequency count and restaurant columns | raw id would be memorised |
| order_ts | replaced by hour features | raw text replaced by hour, peak flag and sine/cosine of hour |
| delivery_time_min | excluded (the target) | it is the target |
| cancelled | excluded | outcome of the order, unknown when the estimate is shown |
| refund_issued | excluded | recorded after the outcome |
| is_value_outlier | excluded | flag built from the training set, not an order property |
| prep_time_min | kept | WRITE YOUR OWN REASON: is it known when the estimate is shown? |
| rider_load | kept | WRITE YOUR OWN REASON: is it known when the rider is assigned? |

## 3. Linear and k-nearest-neighbours models

Cross-validated RMSE for each k (5-fold, shuffled, seed 42):

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 7.7516 | 0.1914 |
| 5 | 7.3126 | 0.2224 |
| 7 | 7.1601 | 0.2578 |
| 9 | 7.0665 | 0.2405 |
| 11 | 7.0262 | 0.2467 |
| 13 | 7.0246 | 0.2591 |
| 15 | 7.0139 | 0.2658 |
| 17 | 7.0038 | 0.2596 |
| 19 | 7.0204 | 0.2478 |
| 21 | 7.0334 | 0.2514 |
| 23 | 7.0440 | 0.2461 |
| 25 | 7.0736 | 0.2507 |
| 27 | 7.0831 | 0.2536 |
| 29 | 7.1060 | 0.2529 |
| 31 | 7.1142 | 0.2505 |

Chosen k: 17.

Three largest linear coefficients:

| feature | minutes | meaning |
|---|---|---|
| cat__weather_heavy_rain | 14.0762 | minutes versus the baseline weather=clear |
| num__distance_km | 4.1739 | minutes per one unit of distance_km |
| cat__weather_rain | 6.0254 | minutes versus the baseline weather=clear |

## 4. Regularisation

- Ridge: best parameters {'model__alpha': np.float64(2.154434690031882)}, cross-validated RMSE 4.7965
- Lasso: best parameters {'model__alpha': np.float64(0.016681005372000592)}, cross-validated RMSE 4.7939
- ElasticNet: best parameters {'model__alpha': np.float64(0.002682695795279727), 'model__l1_ratio': 0.8}, cross-validated RMSE 4.7956

Lasso sets 12 coefficients exactly to zero: ['num__items', 'num__hour_sin', 'num__hour_cos', 'num__rest_freq', 'num__price_tier', 'cat__city_Mumbai', 'cat__city_Pune', 'cat__payment_mode_cod', 'cat__payment_mode_wallet', 'cat__cuisine_Pizza', 'cat__cuisine_South Indian', 'cat__distance_band_short']

> TODO (your own words): why can Lasso set coefficients to zero while Ridge cannot?

## 5. Tree ensembles

- Random forest out-of-bag R-squared: 0.8657
- Random forest R-squared on the ETA validation split: 0.8623 (test R-squared, reporting only: 0.8615)
- XGBoost best iteration with early stopping on the same validation split: 128

Top five features, impurity-based importance:

| index | importance |
|---|---|
| num__distance_km | 0.6776 |
| num__prep_time_min | 0.1502 |
| num__dist_x_rain | 0.0593 |
| num__rider_load | 0.0246 |
| num__is_peak | 0.0234 |

Top five features, permutation importance (RMSE increase on the validation split):

| index | importance |
|---|---|
| num__distance_km | 10.1723 |
| num__prep_time_min | 3.3620 |
| num__dist_x_rain | 1.5400 |
| num__is_peak | 0.7123 |
| num__rider_load | 0.6803 |

> TODO (your own words): one sentence on why the two rankings may disagree.

## 6. Tuning and experiment log

Experiment log: experiments/experiment_log.csv with 35 rows; data_version is the SHA-256 of data/train.csv: 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411.
Chosen configuration: R04 (Lasso), picked by cross-validated RMSE only. Final test RMSE 4.914, MAE 3.526, R-squared 0.8890.

## 7. Residual and segment analysis (test set)

Residual mean -0.049, residual standard deviation 4.914.

RMSE by city:

| city | rmse | residual_sd | orders |
|---|---|---|---|
| Bengaluru | 4.6177 | 4.6219 | 518 |
| Delhi | 4.7354 | 4.7404 | 450 |
| Hyderabad | 4.9206 | 4.9264 | 426 |
| Mumbai | 4.8181 | 4.8227 | 525 |
| Pune | 5.4623 | 5.4551 | 473 |

RMSE by distance band:

| band | rmse | residual_sd | orders |
|---|---|---|---|
| short (up to 3 km) | 3.5929 | 3.5903 | 950 |
| medium (3 to 6 km) | 4.1508 | 4.1527 | 866 |
| long (over 6 km) | 5.2279 | 5.2332 | 485 |

Orders with missing distance (in no band):

| index | rmse | residual_sd | orders |
|---|---|---|---|
| distance missing | 13.7927 | 13.8290 | 91 |

> TODO (your own words): does the spread of errors grow with distance? How should the estimate be shown to customers?
> TODO (your own words): a typical estimate is off by X minutes; two sentences on limitations and the least reliable segment.

## 8. Saved model

- File: models/eta_pipeline.joblib, size 0.00 MB.
- SHA-256: 2796a75c185289ce5f7bb8fe6d22c4113ed0ca0908b61e5cab3e12b6f8916baf
- Test prediction on five rows worked: [49.3, 57.1, 58.8, 35.5, 58.7]
- Never load a model file from an untrusted source: loading runs code stored in the file.
