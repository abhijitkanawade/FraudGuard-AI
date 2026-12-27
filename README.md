# FraudGuard-AI
AI-powered real-time fraud detection system using machine learning and MLOps.

**A portfolio demo on synthetic data, not a production fraud system.**

## Features
- Isolation Forest scoring with Low / Medium / High risk
- FastAPI endpoints and a responsive dashboard
- Data validation, precision / recall / F1, confusion matrix, model versioning
- Outcome-only logging and a basic drift check

## Architecture
`frontend/` -> `api/index.py` (FastAPI) -> `ml/core.py` -> `models/model.joblib`

Tech: Python, scikit-learn, NumPy, pandas, Matplotlib, FastAPI, HTML/CSS/JS, GitHub Actions, Vercel.

## Run locally
```bash
pip install -r requirements-dev.txt uvicorn
python -m training.train
python -m pytest -q
uvicorn api.index:app --reload   # API docs at http://127.0.0.1:8000/docs
```
The dashboard is served by Vercel; use `vercel dev` to run it with the API.

## API
- `POST /api/predict` with `amount, hour, distance_km, txns_24h, merchant_risk`
- `GET /api/health`
- `GET /api/stats`

## MLOps workflow
To enable CI, create `.github/workflows/ci.yml` with the contents of `training/ci.yml`.

1. Every push then trains, evaluates and tests in GitHub Actions.
2. Retrain weekly, or from Actions > CI and retrain > Run workflow; the new model and `metadata.json` are committed.
3. Vercel redeploys from `main`. Until a model is committed, the API trains one at startup.
4. To roll back, revert the retrain commit.

Drift and live counts are kept in memory per server instance and reset on restart.

## Deployment
Import this repository in Vercel (no environment variables needed).

## Screenshots
_To be added._

## Future improvements
Persistent logging and monitoring, labelled-data evaluation, authentication and rate limiting.
