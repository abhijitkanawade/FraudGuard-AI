"""FastAPI app, run by Vercel as a serverless function."""
import json
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from ml import core

app = FastAPI(title="FraudGuard AI")
MODEL = core.load()
recent = deque(maxlen=500)  # per server instance only; resets on restart
hits = {}  # client address -> times of recent requests (per instance)
LIMIT = 30  # predictions per minute
DEMO_X, _ = core.generate(n=300, seed=1)
DEMO = [{**dict(zip(core.FEATURES, row.round(2).tolist())), **result}
        for row, result in zip(DEMO_X, core.score(MODEL, DEMO_X))]


class Transaction(BaseModel):
    amount: float = Field(ge=0, le=1e7)
    hour: int = Field(ge=0, le=23)
    distance_km: float = Field(ge=0, le=20000)
    txns_24h: int = Field(ge=0, le=500)
    merchant_risk: float = Field(ge=0, le=1)


def rate_limit(request: Request):
    client = request.headers.get("x-forwarded-for", "local").split(",")[0].strip()
    now = time.time()
    if len(hits) > 1000:
        hits.clear()
    times = [t for t in hits.get(client, []) if now - t < 60]
    if len(times) >= LIMIT:
        raise HTTPException(429, "Too many requests. Try again in a minute.")
    hits[client] = times + [now]


@app.post("/api/predict")
def predict(tx: Transaction, request: Request):
    rate_limit(request)
    row = [getattr(tx, name) for name in core.FEATURES]
    try:
        result = core.score(MODEL, [row])[0]
    except ValueError as error:
        raise HTTPException(422, str(error))
    recent.append(row)
    # Log only the outcome: no names, card numbers or raw inputs
    print(json.dumps({"event": "prediction", "model": MODEL["version"], **result}))
    return {**result, "model_version": MODEL["version"]}


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": True, "model_version": MODEL["version"]}


@app.get("/api/stats")
def stats():
    suspicious = sum(d["prediction"] == "suspicious" for d in DEMO)
    levels = {k: sum(d["risk_category"] == k for d in DEMO) for k in ("Low", "Medium", "High")}
    return {"data": "synthetic demo", "total": len(DEMO), "suspicious": suspicious,
            "fraud_risk_percent": round(100 * suspicious / len(DEMO), 1), "levels": levels,
            "history": DEMO[:12], "live_predictions": len(recent), "drift": core.drift(MODEL, list(recent))}
