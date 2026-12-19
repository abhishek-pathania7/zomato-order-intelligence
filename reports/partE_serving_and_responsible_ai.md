# Part E: serving, MLOps and responsible AI

## Latency (200 simulated requests through the test client)

| index | latency_ms |
|---|---|
| P50 | 17.0088 |
| P95 | 34.3662 |
| P99 | 49.2848 |

Monitoring snapshot: {'total_predictions': 200, 'total_errors': 0, 'share_flagged_last_100': 0.17, 'latency_p50_ms': 12.885199999971064, 'latency_p95_ms': 25.07211500004581, 'latency_p99_ms': 39.900905999924085}

> TODO (your own words): one sentence on why the P99 matters more than the average.

## Drift detection (reference: data/train.csv)

### (a) Test set

| feature | model_feature | bins_used | ks_statistic | ks_p_value | psi | status |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | yes | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | yes | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | yes | 4 | nan | nan | 0.0007 | no drift |

### (b) Shifted test set (distance_km + 4; 414 rows relabelled heavy_rain so that heavy_rain is 25 percent)

| feature | model_feature | bins_used | ks_statistic | ks_p_value | psi | status |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min | yes | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | yes | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | yes | 4 | nan | nan | 0.2326 | significant drift |

> TODO (your own words): your team's retraining rule in two sentences.

## Fairness by city at the chosen threshold

| city | orders | positives | selection_rate | true_positive_rate | false_positive_rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1313 | 0.4242 | 0.1113 | 0.2059 |
| Delhi | 450 | 25 | 0.1067 | 0.4400 | 0.0871 | 0.2292 |
| Hyderabad | 426 | 29 | 0.1291 | 0.6552 | 0.0907 | 0.3455 |
| Mumbai | 525 | 29 | 0.1657 | 0.6207 | 0.1391 | 0.2069 |
| Pune | 473 | 41 | 0.1226 | 0.5122 | 0.0856 | 0.3621 |

| index | value | flag |
|---|---|---|
| demographic_parity_difference | 0.0590 |  |
| equal_opportunity_difference | 0.2309 |  |
| selection_ratio | 0.6437 | below 0.80: flagged |

> TODO (your own words): interpret honestly (few positives per city) and propose one mitigation with its trade-off.

## Privacy

| file | column_or_key | classification | reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | unique key of one purchase, links to a person |
| orders.csv | customer_id | direct identifier | points to one customer |
| orders.csv | restaurant_id | non-identifying | business, not a person |
| orders.csv | order_ts | quasi-identifier | exact time plus city can single a person out |
| orders.csv | city | quasi-identifier | coarse location |
| orders.csv | items | non-identifying | basket size |
| orders.csv | order_value_inr | non-identifying | amount |
| orders.csv | distance_km | quasi-identifier | proxy for where the customer lives |
| orders.csv | prep_time_min | non-identifying | kitchen time |
| orders.csv | rider_load | non-identifying | operational count |
| orders.csv | weather | non-identifying | weather category |
| orders.csv | payment_mode | quasi-identifier | a rare payment mode narrows a group |
| orders.csv | promo_used | non-identifying | flag |
| orders.csv | delivery_time_min | non-identifying | outcome |
| orders.csv | cancelled | non-identifying | outcome |
| orders.csv | refund_issued | non-identifying | outcome |
| customers.csv | customer_id | direct identifier | points to one customer |
| customers.csv | city | quasi-identifier | coarse location |
| customers.csv | monthly_orders | quasi-identifier | behaviour that can single a customer out when combined |
| customers.csv | avg_order_value_inr | quasi-identifier | behaviour, as above |
| customers.csv | promo_share | non-identifying | aggregate share |
| customers.csv | late_night_share | non-identifying | aggregate share |
| restaurants.csv | restaurant_id | non-identifying | business identifier |
| restaurants.csv | cuisine | non-identifying | business attribute |
| restaurants.csv | rating | non-identifying | business attribute |
| restaurants.csv | avg_prep_min | non-identifying | business attribute |
| restaurants.csv | price_tier | non-identifying | business attribute |
| interactions.csv | user_id | direct identifier | points to one rating user |
| interactions.csv | restaurant_id | non-identifying | business identifier |
| interactions.csv | rating | quasi-identifier | a rating history can re-identify a person |
| tickets.csv | ticket_id | direct identifier | links to one complaint and person |
| tickets.csv | text | quasi-identifier | free text may contain names, numbers or addresses |
| tickets.csv | category | non-identifying | label |
| anomaly_truth.csv | order_id | direct identifier | key of one purchase |
| help_center.json | doc_id | non-identifying | policy identifier |
| help_center.json | text | non-identifying | policy text |
| golden_set.json | question | non-identifying | evaluation question |
| golden_set.json | expected_doc_id | non-identifying | policy identifier |

Pseudonymisation replaces an identifier with a code that can be reversed with a key; anonymisation removes identifiers so that a person cannot be found again. Decision: prediction logs store no identifiers at all, because monitoring does not need them and pseudonymised data is still personal data.

## Human oversight policy

| band | probability_range | orders | cancel_rate | orders_per_1000 | action_cost_inr_per_1000_orders |
|---|---|---|---|---|---|
| no action | below 0.13 | 2076 | 0.0356 | 867.8930 | 0.0000 |
| proactive confirmation message | 0.13 to 0.26 | 211 | 0.1896 | 88.2107 | 1323.1605 |
| human support call | 0.26 and above | 105 | 0.4095 | 43.8963 | 1975.3344 |

Bands come from the Part B cost sweep: the lower edge is the saved threshold 0.13 (message cost INR 15); the upper edge 0.26 is the same sweep with a human call (INR 45) as the false-alarm cost.

