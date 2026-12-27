"""Train, evaluate and save the model. Run: python -m training.train"""
import json
from datetime import datetime, timezone

import joblib
import matplotlib
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support

from ml import core

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = core.MODEL_PATH.parents[1]
    model = core.train()
    X, y = core.generate(seed=42)
    data = pd.DataFrame(X, columns=core.FEATURES).assign(is_fraud=y)
    (root / "data").mkdir(exist_ok=True)
    data.to_csv(root / "data" / "synthetic_transactions.csv", index=False)

    # Evaluate on fresh data the model has not seen
    X_test, y_test = core.generate(n=2000, seed=7)
    predicted = [int(r["prediction"] == "suspicious") for r in core.score(model, X_test)]
    p, r, f1, _ = precision_recall_fscore_support(y_test, predicted, average="binary", zero_division=0)
    matrix = confusion_matrix(y_test, predicted)
    if r < 0.5:
        raise SystemExit(f"Recall too low ({r:.2f}); model not saved")

    core.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, core.MODEL_PATH)
    info = {"version": model["version"], "trained_at": datetime.now(timezone.utc).isoformat(),
            "data": "synthetic", "precision": round(float(p), 3), "recall": round(float(r), 3), "f1": round(float(f1), 3),
            "confusion_matrix": matrix.tolist()}
    (core.MODEL_PATH.parent / "metadata.json").write_text(json.dumps(info, indent=2))
    ConfusionMatrixDisplay(matrix, display_labels=["Normal", "Fraud"]).plot()
    plt.savefig(core.MODEL_PATH.parent / "confusion_matrix.png")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
