from fastapi.testclient import TestClient

from api.index import app
from ml import core

client = TestClient(app)
NORMAL = {"amount": 600, "hour": 14, "distance_km": 5, "txns_24h": 3, "merchant_risk": 0.2}
ODD = {"amount": 40000, "hour": 2, "distance_km": 1500, "txns_24h": 18, "merchant_risk": 0.85}


def test_model_loads():
    assert core.load()["version"].startswith("iforest-")


def test_health_and_stats():
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/stats").json()["total"] == 300


def test_prediction_ranks_odd_above_normal():
    normal = client.post("/api/predict", json=NORMAL).json()
    odd = client.post("/api/predict", json=ODD).json()
    assert odd["risk_score"] > normal["risk_score"]
    assert odd["prediction"] == "suspicious"
    assert normal["risk_category"] == "Low"


def test_bad_input_is_rejected():
    assert client.post("/api/predict", json={**NORMAL, "hour": 30}).status_code == 422


def test_rate_limit():
    headers = {"x-forwarded-for": "203.0.113.9"}
    codes = [client.post("/api/predict", json=NORMAL, headers=headers).status_code for _ in range(31)]
    assert codes[-1] == 429
