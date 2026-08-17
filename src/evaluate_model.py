"""Model evaluation helpers shared by training and analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Selection weights: recall is deliberately weighted highest because in a
# healthcare setting it is more harmful to miss a diabetic patient than to
# trigger an unnecessary follow-up. Weights are applied to macro-averaged
# scores to keep the comparison fair across the imbalanced target.
SELECTION_WEIGHTS = {
    "Recall": 0.35,
    "Precision": 0.25,
    "F1-Score": 0.20,
    "ROC-AUC": 0.10,
    "Accuracy": 0.10,
}


def evaluate_binary_model(model, X_test, y_test) -> dict:
    """Evaluate a fitted estimator and return scalar metrics plus arrays."""
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        y_prob = proba[:, 1] if proba.shape[1] == 2 else proba[:, -1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test)
    else:
        y_prob = y_pred.astype(float)

    metrics = {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "F1-Score": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_test, y_prob)),
        "Recall (Diabetes)": float(
            recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_pred": np.asarray(y_pred),
        "y_prob": np.asarray(y_prob),
    }
    return metrics


def selection_score(metrics: dict) -> float:
    """Weighted score used to pick the best model (recall-first)."""
    score = sum(
        SELECTION_WEIGHTS.get(metric, 0.0) * float(metrics.get(metric, 0.0))
        for metric in SELECTION_WEIGHTS
    )
    return round(score, 4)


def build_results_dataframe(records: list[dict]) -> pd.DataFrame:
    """Convert per-model evaluation records into a clean comparison table."""
    columns = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC",
        "Recall (Diabetes)",
        "Selection Score",
        "Training Samples",
    ]
    rows = []
    for rec in records:
        rows.append(
            {
                "Model": rec["name"],
                "Accuracy": round(rec["metrics"]["Accuracy"], 4),
                "Precision": round(rec["metrics"]["Precision"], 4),
                "Recall": round(rec["metrics"]["Recall"], 4),
                "F1-Score": round(rec["metrics"]["F1-Score"], 4),
                "ROC-AUC": round(rec["metrics"]["ROC-AUC"], 4),
                "Recall (Diabetes)": round(rec["metrics"]["Recall (Diabetes)"], 4),
                "Selection Score": selection_score(rec["metrics"]),
                "Training Samples": rec.get("training_samples", ""),
            }
        )
    return pd.DataFrame(rows, columns=columns)
