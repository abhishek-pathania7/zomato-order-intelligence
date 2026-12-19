# Decision records and risk register

## Decision 1: serve both models as saved scikit-learn pipelines
- Context: training and serving features can drift apart (training-serving skew).
- Decision: build_features is the first step of every saved pipeline, with the training frequency counts stored inside it.
- Consequence: the API cannot recompute features differently; the model files must be loaded only from trusted sources.

## Decision 2: choose the cancel-risk threshold by business cost, not 0.5
- Context: a missed cancellation costs INR 120, a needless call INR 15.
- Decision: threshold from the cost sweep on training out-of-fold predictions, stored in models/cancel_threshold.json.
- Consequence: more flags and lower expected cost, at the price of many false alarms.

## Decision 3: log no identifiers at all
- Context: monitoring needs predictions and latency, not people.
- Decision: prediction logs hold timestamp, model version, endpoint, prediction, confidence and latency only.
- Consequence: individual predictions cannot be traced back to a customer when investigating a complaint.

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Input drift (for example longer distances) | medium | ETA errors grow | drift report and retraining rule |
| Prompt injection against the assistant | medium | wrong or leaked answers | two-level input guard, grounded answers, refusal threshold |
| Unequal flag rates between cities | low | unfair extra calls | fairness report and review |
| Untrusted model file | low | code execution | load only files produced by the pipeline |
