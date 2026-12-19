"""FastAPI service: ETA, cancel-risk and support endpoints."""
import hashlib
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import support
from guardrails import input_guard, output_guard
from mlops.monitoring import METRICS
from src.features import CATEGORICAL, NUMERIC

ROOT = Path(__file__).resolve().parent.parent
LOG_FILE = ROOT / "logs" / "predictions.jsonl"
MODELS = {}


def _sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


@asynccontextmanager
async def lifespan(_app):
    """Load both saved pipelines once at start-up (they embed build_features as their first step)."""
    for name in ("eta", "cancel"):
        path = ROOT / "models" / f"{name}_pipeline.joblib"
        MODELS[name] = joblib.load(path)
        MODELS[f"{name}_version"] = f"{name}-{_sha256(path)[:8]}"
    MODELS["threshold"] = json.load(open(ROOT / "models" / "cancel_threshold.json"))["threshold"]
    yield


app = FastAPI(title="Zomato Order Intelligence API", lifespan=lifespan)


class OrderIn(BaseModel):
    order_ts: str
    restaurant_id: int = Field(ge=1)
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(ge=0)
    rider_load: float = Field(ge=0)
    promo_used: int = Field(ge=0, le=1)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def _log(endpoint, version, prediction, confidence, latency_ms, flag=None):
    """One JSON line per request: never the request body, personal data or any key."""
    LOG_FILE.parent.mkdir(exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(), "model_version": version, "endpoint": endpoint,
            "prediction": prediction, "confidence": confidence, "latency_ms": round(latency_ms, 3)}
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    METRICS.record(latency_ms, flag)


@app.get("/")
def welcome():
    return {"message": "Welcome to the Zomato Order Intelligence API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"version": MODELS["eta_version"], "algorithm": type(MODELS["eta"].steps[-1][1]).__name__},
                       "cancel_risk": {"version": MODELS["cancel_version"], "algorithm": type(MODELS["cancel"].steps[-1][1]).__name__,
                                       "threshold": MODELS["threshold"]}},
            "numeric_features": NUMERIC, "categorical_features": CATEGORICAL}


@app.get("/metrics")
def metrics():
    return METRICS.snapshot()


@app.post("/predict/eta")
def predict_eta(order: OrderIn):
    start = time.perf_counter()
    try:
        eta = float(MODELS["eta"].predict(pd.DataFrame([order.model_dump()]))[0])
    except Exception as exc:
        METRICS.record(0, error=True)
        raise HTTPException(status_code=500, detail="prediction failed") from exc
    _log("/predict/eta", MODELS["eta_version"], {"eta_minutes": round(eta, 2)}, 0.95, (time.perf_counter() - start) * 1000)
    return {"eta_minutes": eta, "model_version": MODELS["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderIn):
    start = time.perf_counter()
    try:
        prob = float(MODELS["cancel"].predict_proba(pd.DataFrame([order.model_dump()]))[0, 1])
    except Exception as exc:
        METRICS.record(0, error=True)
        raise HTTPException(status_code=500, detail="prediction failed") from exc
    flag = prob >= MODELS["threshold"]
    _log("/predict/cancel-risk", MODELS["cancel_version"], {"cancel_probability": round(prob, 4), "flag": bool(flag)},
         round(max(prob, 1 - prob), 4), (time.perf_counter() - start) * 1000, flag)
    return {"cancel_probability": prob, "flag": bool(flag), "threshold": MODELS["threshold"],
            "model_version": MODELS["cancel_version"]}


@app.post("/support/ask")
def support_ask(body: AskIn):
    start = time.perf_counter()
    injection = input_guard.check_injection(body.question)
    harmful, harmful_reply = input_guard.harmful_policy(body.question)
    similarity = 0.0
    if injection["blocked"]:
        answer, refused, sources = support.REFUSAL, True, []
    elif harmful != "allow":
        answer, refused, sources = harmful_reply, True, []
    else:
        result = support.answer(body.question)
        answer, refused, sources, similarity = (output_guard.sanitize(result["answer"]), result["refused"],
                                                result["sources"], result["similarity"])
    _log("/support/ask", "support-v1", {"refused": refused}, round(similarity, 4), (time.perf_counter() - start) * 1000)
    return {"answer": answer, "refused": refused, "sources": sources,
            "guardrails": {"injection": injection, "harmful_content": harmful, "top_similarity": similarity}}
