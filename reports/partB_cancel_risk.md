# Part B, Stage 2: cancellation-risk classifier

## 9. Framing and imbalance

Positive class: cancelled = 1 (the rare event).

| index | not_cancelled (0) | cancelled (1) | positive_rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

- Accuracy of a never-cancelled dummy classifier on the test set: 0.9344
- Precision-recall AUC of a no-skill classifier (the positive rate): 0.0656

> TODO (your own words): two sentences on why accuracy and ROC-AUC are poor headline metrics here and why precision-recall AUC is preferred.

## 10. Leakage audit

Logistic regression with refund_issued and delivery_time_min added: test ROC-AUC 0.9978 (reporting figure; far above any honest model).

> TODO (your own words): why refund_issued and delivery_time_min are unavailable at order time.

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier |
| customer_id | excluded | identifier |
| restaurant_id | replaced by frequency count | raw id would be memorised |
| order_ts | replaced by hour features | replaced by hour features |
| cancelled | excluded (the target) | it is the target |
| refund_issued | excluded | issued after a cancellation, so it nearly spells out the answer |
| delivery_time_min | excluded | only known after delivery, and a cancelled order never gets delivered |
| is_value_outlier | excluded | flag built from the training set |
| prep_time_min | kept | WRITE YOUR OWN REASON (order-time availability) |
| rider_load | kept | WRITE YOUR OWN REASON (order-time availability) |

## 11. Logistic regression

Default at 0.5: confusion matrix [[TN, FP], [FN, TP]] = [[2227, 8], [144, 13]], precision 0.6190, recall 0.0828, F1 0.1461.
Precision, recall and F1 computed by hand from the confusion-matrix cells equal the library values (assertions passed).

Class predictions versus predicted probabilities for five test orders:

| test_row | predicted_probability | class_prediction_at_0.5 | actual |
|---|---|---|---|
| 373 | 0.8194 | 1 | 1 |
| 1913 | 0.5549 | 1 | 0 |
| 98 | 0.3588 | 0 | 0 |
| 874 | 0.1747 | 0 | 0 |
| 906 | 0.0450 | 0 | 0 |

With balanced class weights at 0.5: confusion matrix [[1646, 589], [42, 115]], precision 0.1634, recall 0.7325, F1 0.2671.

## 12. Resampling inside the validation loop

Stratified 5-fold cross-validation (shuffle=True, random_state=42), the same folds for every approach. SMOTE sits inside an imblearn Pipeline, so it only ever sees training folds.

| approach | precision | recall | f1 | pr_auc | pr_auc_fold_sd | roc_auc |
|---|---|---|---|---|---|---|
| a_logreg_default | 0.4894 | 0.0495 | 0.0894 | 0.2631 | 0.0353 | 0.7790 |
| b_logreg_class_weights | 0.1531 | 0.6854 | 0.2502 | 0.2514 | 0.0299 | 0.7767 |
| c_logreg_smote_in_folds | 0.1539 | 0.6870 | 0.2514 | 0.2545 | 0.0304 | 0.7755 |
| d_random_forest_class_weights | 0.2424 | 0.3899 | 0.2985 | 0.2466 | 0.0296 | 0.7667 |
| e_xgboost_scale_pos_weight | 0.1703 | 0.6278 | 0.2678 | 0.2626 | 0.0236 | 0.7771 |

Best by mean cross-validated precision-recall AUC: a_logreg_default.
Gap between the two best means: 0.0005; fold standard deviation of the best: 0.0353; near-tie: True.

## 13. Decision tree and pruning

- Unpruned tree: train PR-AUC 1.0000, test PR-AUC 0.0778 (gap 0.9222).
- Pruned tree (max_depth=4, min_samples_leaf=100): train PR-AUC 0.2033, test PR-AUC 0.2155 (gap -0.0122).
- Root Gini impurity by hand 0.122292; it equals the library value (assertion passed).

Rules of the pruned tree:

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.07
|   |   |   |--- num__order_value_inr <= 0.03
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.03
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.07
|   |   |   |--- num__order_value_inr <= -0.10
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.10
|   |   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- num__order_value_inr <= -0.04
|   |   |   |--- num__rider_load <= -0.35
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  -0.35
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.04
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- class: 0

```

## 14. Threshold chosen by business cost

Costs: a missed cancellation INR 120, a needless flag INR 15. Sweep 0.05 to 0.95 on training out-of-fold probabilities of a_logreg_default.
Chosen threshold: 0.13 (saved in models/cancel_threshold.json).

| setting | tn | fp | fn | tp | precision | recall | f1 | cost_inr_per_1000 |
|---|---|---|---|---|---|---|---|---|
| chosen 0.13 | 2002 | 233 | 74 | 83 | 0.2627 | 0.5287 | 0.3510 | 5173.4950 |
| default 0.5 | 2227 | 8 | 144 | 13 | 0.6190 | 0.0828 | 0.1461 | 7274.2475 |

Test precision-recall AUC of the final model: 0.3350.

## 15. SHAP explanation (XGBoost)

Global importance, five features with the highest mean absolute SHAP value:

| index | mean_abs_shap |
|---|---|
| num__rider_load | 0.4744 |
| num__order_value_inr | 0.4345 |
| num__distance_km | 0.4237 |
| cat__payment_mode_cod | 0.4114 |
| num__promo_used | 0.2247 |

Three test orders (base value plus the SHAP sum equals the raw margin to within 1e-4; assertions passed):

| order | test_row | base_value | raw_margin | probability | top_three_contributions |
|---|---|---|---|---|---|
| highest risk | 2138 | 0.0831 | 2.8718 | 0.9464 | num__distance_km (+1.021), cat__payment_mode_cod (+0.609), num__rider_load (+0.448) |
| near the median | 405 | 0.0831 | -0.9042 | 0.2882 | num__rider_load (+0.576), num__distance_km (-0.549), num__rating (-0.531) |
| lowest risk | 1722 | 0.0831 | -3.9929 | 0.0181 | num__order_value_inr (-1.525), num__avg_prep_min (-0.771), num__rider_load (-0.555) |

Order (test row 2138, highest risk): risk 94.6%; the main driver is num__distance_km, which raises the risk.
Order (test row 405, near the median): risk 28.8%; the main driver is num__rider_load, which raises the risk.
Order (test row 1722, lowest risk): risk 1.8%; the main driver is num__order_value_inr, which lowers the risk.

> TODO (your own words): rewrite the three sentences above the way an operations manager would read them.

## 16. Saved model

- models/cancel_pipeline.joblib (0.00 MB), SHA-256 e05a965019c0d724eb2ed0cb401592c81d37700a7a744c3a120e935b17ed8108
- models/cancel_threshold.json
