# Model card: delivery-time (ETA) model

## Intended use
Show customers a delivery-time estimate at order time. Not for rider pay, penalties or any decision about a person.

## Training data
data/train.csv (9568 synthetic orders, seed 2026 generator, cleaned in Part A). Algorithm: Lasso, chosen by cross-validated RMSE.

## Metrics (test set)
RMSE 4.914 min, MAE 3.526 min, R-squared 0.8890. RMSE by city:

| city | rmse_min |
|---|---|
| Bengaluru | 4.6177 |
| Delhi | 4.7354 |
| Hyderabad | 4.9206 |
| Mumbai | 4.8181 |
| Pune | 5.4623 |

## Limitations
Trained on synthetic data; unreliable when distance is missing (imputed) and outside the 0.4 to 18 km range seen in training.

## Ethical considerations
Estimates must be shown as a range, not a promise. The model must not be used to blame riders for delays.

Latency, drift and fairness figures: see reports/partE_serving_and_responsible_ai.md.
