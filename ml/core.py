"""Data, validation, model and drift logic. All data here is SYNTHETIC."""
import hashlib
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

FEATURES = ["amount", "hour", "distance_km", "txns_24h", "merchant_risk"]
LIMITS = {"amount": (0, 1e7), "hour": (0, 23), "distance_km": (0, 20000), "txns_24h": (0, 500), "merchant_risk": (0, 1)}
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"


def generate(n=5000, fraud_rate=0.03, seed=42):
    """Return (features, labels). Fraud rows are larger, farther, later and more frequent."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    pick = lambda normal, fraud: np.where(y == 1, fraud, normal)
    X = np.column_stack([
        pick(rng.lognormal(6.5, 0.8, n), rng.lognormal(9.5, 0.8, n)).clip(0, 1e7),
        pick(np.clip(rng.normal(14, 4, n), 0, 23), rng.integers(0, 6, n)).round(),
        pick(rng.exponential(8, n), rng.exponential(600, n)).clip(0, 20000),
        pick(rng.poisson(3, n), rng.poisson(12, n)),
        pick(rng.beta(2, 8, n), rng.beta(6, 3, n)),
    ])
    return X, y


def validate(X):
    if X.ndim != 2 or X.shape[1] != len(FEATURES) or not np.isfinite(X).all():
        raise ValueError("Data has the wrong shape or missing values")
    for i, name in enumerate(FEATURES):
        low, high = LIMITS[name]
        if X[:, i].min() < low or X[:, i].max() > high:
            raise ValueError(f"{name} must be between {low} and {high}")


def transform(X):
    """Log-scale the long-tailed columns (amount, distance)."""
    X = np.array(X, dtype=float)
    X[:, [0, 2]] = np.log1p(X[:, [0, 2]])
    return X


def train(seed=42):
    X, _ = generate(seed=seed)
    validate(X)
    forest = IsolationForest(n_estimators=100, random_state=seed).fit(transform(X))
    raw = -forest.score_samples(transform(X))
    return {
        "forest": forest,
        "threshold": float(np.quantile(raw, 0.97)),
        "scale": float(raw.std() * 0.5),
        "mean": X.mean(axis=0),
        "std": X.std(axis=0),
        "version": "iforest-" + hashlib.sha256(X.tobytes()).hexdigest()[:8],
    }


def load():
    """Use the saved model; train in memory if there is none yet."""
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else train()


def score(model, X):
    X = np.array(X, dtype=float)
    validate(X)
    raw = -model["forest"].score_samples(transform(X))
    risk = 100 / (1 + np.exp(-(raw - model["threshold"]) / model["scale"]))
    return [
        {
            "prediction": "suspicious" if r >= 50 else "normal",
            "anomaly_score": round(float(a), 4),
            "risk_score": round(float(r), 1),
            "risk_category": "High" if r >= 70 else "Medium" if r >= 35 else "Low",
        }
        for a, r in zip(raw, risk)
    ]


def drift(model, rows):
    """Basic check: how far recent averages moved from training, in standard deviations."""
    if len(rows) < 30:
        return {"status": "not enough data", "samples": len(rows)}
    shift = np.abs(np.mean(rows, axis=0) - model["mean"]) / model["std"]
    return {"status": "drift" if shift.max() > 0.5 else "stable", "samples": len(rows),
            "shift": dict(zip(FEATURES, shift.round(2).tolist()))}
