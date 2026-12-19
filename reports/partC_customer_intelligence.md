# Part C: customer intelligence

## 1. Segmentation: K-means for K = 2 to 7

| K | wcss | dunn_index |
|---|---|---|
| 2 | 3587.0425 | 0.1740 |
| 3 | 900.6426 | 0.3342 |
| 4 | 811.7905 | 0.0108 |
| 5 | 741.7513 | 0.0138 |
| 6 | 702.1487 | 0.0282 |
| 7 | 667.2131 | 0.0282 |

Rule used to read the elbow: the K where the drop in WCSS shrinks the most (largest bend). It points to K = 3.
Dunn index at the chosen K: 0.3342.

> TODO (your own words): choose K and justify it using both the WCSS elbow and the Dunn index.

## 2. Segment profiles (K = 3) and PCA

| segment | customers | business_name | monthly_orders | avg_order_value_inr | promo_share | late_night_share | suggested_action |
|---|---|---|---|---|---|---|---|
| 0 | 338 | Late-night big spenders | 5.0760 | 647.2679 | 0.1501 | 0.4016 | Add late-night rider capacity and premium late-night offers |
| 1 | 842 | Occasional light users (segment 1) | 3.0630 | 280.6185 | 0.1008 | 0.0545 | Run a win-back campaign with one targeted welcome-back offer |
| 2 | 620 | Frequent deal-seekers | 9.0079 | 421.3138 | 0.4508 | 0.0974 | Offer a loyalty or subscription plan with capped promo codes |

Business names and actions are first drafts from the table above.

> TODO (your own words): check the names and actions against the means.

| index | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Components needed for 95 percent of the variance: 3.

PCA coordinates of the cluster centroids:

| segment | PC1 | PC2 |
|---|---|---|
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |

> TODO (your own words): two sentences on a limitation of PCA for these data.

## 3. Anomaly detection

Cleaned orders (train and test together): 11960; abnormal baskets in anomaly_truth.csv that are present: 120.

| index | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score (|z| > 3) | 120.0000 | 120.0000 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (1.5 x IQR) | 156.0000 | 120.0000 | 0.7692 | 1.0000 | 0.8696 |
| isolation forest (0.01) | 120.0000 | 117.0000 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity of the isolation forest

| index | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| contamination 0.005 | 60.0000 | 60.0000 | 1.0000 | 0.5000 | 0.6667 |
| contamination 0.01 | 120.0000 | 117.0000 | 0.9750 | 0.9750 | 0.9750 |
| contamination 0.02 | 240.0000 | 120.0000 | 0.5000 | 1.0000 | 0.6667 |

Skewness of order_value_inr on the cleaned orders: 10.455.

> TODO (your own words, at most 120 words): which method would you deploy, judging from your own tables, and are the z-score failure conditions (strong skew, masking of the mean and standard deviation) present here?

## 5. Item-based collaborative filtering

- Matrix sparsity (19694 ratings, 3000 users x 80 restaurants): 0.9179
- Neighbour rule: the user's training-rated restaurants with positive similarity to the target, at most 10, highest similarity first (ties by smaller restaurant_id); prediction = user mean + sum(sim x centred rating) / sum(|sim|); fall back to the user mean, then to the global training mean.
- Test RMSE, global-mean predictor: 1.1751
- Test RMSE, item-based predictor: 1.0055

> TODO (your own words): which is lower, and one reason grounded in the sparsity figure.

Top-5 recommendations (restaurants the user has not rated anywhere in interactions.csv):

User 1:

| index | restaurant_id | predicted |
|---|---|---|
| 0 | 71 | 2.4691 |
| 1 | 58 | 2.3439 |
| 2 | 56 | 2.2886 |
| 3 | 46 | 2.2824 |
| 4 | 6 | 2.2787 |

User 2:

| index | restaurant_id | predicted |
|---|---|---|
| 0 | 42 | 4.7815 |
| 1 | 68 | 4.7236 |
| 2 | 10 | 4.6988 |
| 3 | 8 | 4.6801 |
| 4 | 59 | 4.6446 |

User 3:

| index | restaurant_id | predicted |
|---|---|---|
| 0 | 1 | 4.0000 |
| 1 | 11 | 4.0000 |
| 2 | 12 | 4.0000 |
| 3 | 13 | 4.0000 |
| 4 | 14 | 4.0000 |

