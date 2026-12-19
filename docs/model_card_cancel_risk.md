# Model card: cancellation-risk classifier

## Intended use
Flag orders that may be cancelled so operations can send a confirmation message or call. Never used to deny service to a customer.

## Training data
data/train.csv (9568 synthetic orders); about 6.5 percent positives. Algorithm: LogisticRegression; leak-free feature set (refund_issued and delivery_time_min excluded).

## Metrics (test set)
Precision-recall AUC 0.335 (no-skill 0.066); decision threshold 0.13 chosen by business cost on training out-of-fold predictions. Per city:

| city | orders | positives | selection_rate | true_positive_rate | false_positive_rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1313 | 0.4242 | 0.1113 | 0.2059 |
| Delhi | 450 | 25 | 0.1067 | 0.4400 | 0.0871 | 0.2292 |
| Hyderabad | 426 | 29 | 0.1291 | 0.6552 | 0.0907 | 0.3455 |
| Mumbai | 525 | 29 | 0.1657 | 0.6207 | 0.1391 | 0.2069 |
| Pune | 473 | 41 | 0.1226 | 0.5122 | 0.0856 | 0.3621 |

## Limitations
Few positive orders per city, so city-level rates are noisy. Probabilities are not calibrated.

## Ethical considerations
A flag leads to a message or a call, never to a refusal. Fairness measures by city are monitored (see the report).

Latency, drift and fairness figures: see reports/partE_serving_and_responsible_ai.md.
