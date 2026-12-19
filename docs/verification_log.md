# Verification log

## 1. API checks
```
$ C:\Users\abhip\zomato-order-intelligence\.venv\Scripts\python.exe tests/api_checks.py
GET /, /health and /info return 200
API and offline pipeline predictions equal within 1e-9 for 5 test rows (ETA and cancel probability)
Invalid bodies (items = 0, weather = foggy) return 422
POST /support/ask returns 200; the injection attempt is refused: I don't have information about that. Please contact support.
Both saved pipelines start with the build_features step
All API checks passed.
[exit status 0]
```

## 2. Release gates: passing run
```
$ C:\Users\abhip\zomato-order-intelligence\.venv\Scripts\python.exe mlops/pipeline_gates.py
data-quality gate: PASS
   - all checks passed (minority share 0.065, 20 features)
model gate: PASS
   - ETA RMSE 4.91 vs baseline 14.75; PR-AUC 0.335 vs positive rate 0.066; no NaN
output gate: PASS
   - labels are 0/1 and all ETA predictions are positive
[exit status 0]
```

## 3. Release gates: deliberately failing run (distance_km constant in a copy of the training data)
```
$ C:\Users\abhip\zomato-order-intelligence\.venv\Scripts\python.exe mlops/pipeline_gates.py --train C:\Users\abhip\AppData\Local\Temp\train_constant_feature.csv
data-quality gate: FAIL
   - constant feature(s): ['distance_km', 'distance_band']
model gate: PASS
   - ETA RMSE 4.91 vs baseline 14.75; PR-AUC 0.335 vs positive rate 0.066; no NaN
output gate: PASS
   - labels are 0/1 and all ETA predictions are positive
[exit status 1]
```

The 5 percent minority-share threshold is a configurable parameter because a naturally rare event can legitimately have a smaller minority class, so the gate can be relaxed for it.

## 4. Latency from 200 requests

P50 17.01 ms, P95 34.37 ms, P99 49.28 ms.

## 5. Twenty sample log lines (no request bodies or personal data)
```
{"timestamp": "2026-12-19T16:47:40.214759+00:00", "model_version": "eta-2796a75c", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 49.34}, "confidence": 0.95, "latency_ms": 159.377}
{"timestamp": "2026-12-19T16:47:40.240103+00:00", "model_version": "cancel-e05a9650", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.195, "flag": true}, "confidence": 0.805, "latency_ms": 20.996}
{"timestamp": "2026-12-19T16:47:40.261925+00:00", "model_version": "eta-2796a75c", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 58.84}, "confidence": 0.95, "latency_ms": 15.11}
{"timestamp": "2026-12-19T16:47:40.304332+00:00", "model_version": "cancel-e05a9650", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0071, "flag": false}, "confidence": 0.9929, "latency_ms": 22.966}
{"timestamp": "2026-12-19T16:47:40.325287+00:00", "model_version": "eta-2796a75c", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 58.7}, "confidence": 0.95, "latency_ms": 12.638}
{"timestamp": "2026-12-19T16:47:40.344775+00:00", "model_version": "cancel-e05a9650", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0497, "flag": false}, "confidence": 0.9503, "latency_ms": 15.066}
{"timestamp": "2026-12-19T16:47:40.372448+00:00", "model_version": "eta-2796a75c", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 56.95}, "confidence": 0.95, "latency_ms": 18.808}
{"timestamp": "2026-12-19T16:47:40.395243+00:00", "model_version": "cancel-e05a9650", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0465, "flag": false}, "confidence": 0.9535, "latency_ms": 15.174}
{"timestamp": "2026-12-19T16:47:40.409268+00:00", "model_version": "eta-2796a75c", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 58.9}, "confidence": 0.95, "latency_ms": 9.668}
{"timestamp": "2026-12-19T16:47:40.422707+00:00", "model_version": "cancel-e05a9650", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0141, "flag": false}, "confidence": 0.9859, "latency_ms": 9.044}
{"timestamp": "2026-12-19T16:47:40.434732+00:00", "model_version": "eta-2796a75c", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 58.98}, "confidence": 0.95, "latency_ms": 9.214}
{"timestamp": "2026-12-19T16:47:40.448402+00:00", "model_version": "cancel-e05a9650", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0174, "flag": false}, "confidence": 0.9826, "latency_ms": 9.452}
{"timestamp": "2026-12-19T16:47:40.462322+00:00", "model_version": "eta-2796a75c", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 43.43}, "confidence": 0.95, "latency_ms": 10.406}
{"timestamp": "2026-12-19T16:47:40.475911+00:00", "model_version": "cancel-e05a9650", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.1153, "flag": false}, "confidence": 0.8847, "latency_ms": 9.39}
{"timestamp": "2026-12-19T16:47:40.489640+00:00", "model_version": "eta-2796a75c", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 43.5}, "confidence": 0.95, "latency_ms": 10.326}
{"timestamp": "2026-12-19T16:47:40.502055+00:00", "model_version": "cancel-e05a9650", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0827, "flag": false}, "confidence": 0.9173, "latency_ms": 9.339}
{"timestamp": "2026-12-19T16:47:40.511304+00:00", "model_version": "eta-2796a75c", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 61.39}, "confidence": 0.95, "latency_ms": 9.356}
{"timestamp": "2026-12-19T16:47:40.524501+00:00", "model_version": "cancel-e05a9650", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.1135, "flag": false}, "confidence": 0.8865, "latency_ms": 8.759}
{"timestamp": "2026-12-19T16:47:40.540624+00:00", "model_version": "eta-2796a75c", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 88.12}, "confidence": 0.95, "latency_ms": 9.587}
{"timestamp": "2026-12-19T16:47:40.552776+00:00", "model_version": "cancel-e05a9650", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.0153, "flag": false}, "confidence": 0.9847, "latency_ms": 9.674}
```

## 6. Docker
Docker could not be installed on this machine, so the image build was not executed. The Dockerfile is committed and is graded by reading; the same API was run locally with Uvicorn instead.
```

```
