"""Prediction utilities used by the application and for ad-hoc testing.

The saved artifact (``models/best_model.pkl``) is a dictionary containing the
fitted sklearn ``Pipeline`` (preprocessing + classifier) plus metadata such as
the exact feature list, column dtypes and class meanings - so the app only
ever builds inputs from columns that actually exist in the trained model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_preprocessing import MODELS_DIR


def load_model_artifact(path: str | Path | None = None) -> dict:
    """Load the trained model artifact or raise ``FileNotFoundError``."""
    path = Path(path) if path else MODELS_DIR / "best_model.pkl"
    if not path.exists():
        raise FileNotFoundError(
            "Model not available yet. Run `python src/train_model.py` to train the models."
        )
    return joblib.load(path)


def build_sample_frame(artifact: dict, sample: dict) -> pd.DataFrame:
    """Build a correctly-typed one-row DataFrame from user input."""
    features = list(artifact["features"])
    dtypes = artifact.get("feature_dtypes", {})
    row = {}
    for col in features:
        value = sample[col]
        dtype = str(dtypes.get(col, "object"))
        if "int" in dtype:
            row[col] = int(value)
        elif "float" in dtype:
            row[col] = float(value)
        else:
            row[col] = str(value)
    frame = pd.DataFrame([row], columns=features)
    for col in features:
        dtype = str(dtypes.get(col, "object"))
        if "int" in dtype:
            frame[col] = frame[col].astype("int64")
        elif "float" in dtype:
            frame[col] = frame[col].astype("float64")
        else:
            frame[col] = frame[col].astype(str)
    return frame


def predict_single(artifact: dict, sample: dict) -> dict:
    """Run a single prediction and return a structured result."""
    pipeline = artifact["pipeline"]
    frame = build_sample_frame(artifact, sample)
    predicted = int(pipeline.predict(frame)[0])

    proba = pipeline.predict_proba(frame)[0] if hasattr(pipeline, "predict_proba") else None
    confidence = None
    class_probabilities = {}
    if proba is not None:
        confidence = float(proba[predicted])
        labels = list(artifact.get("class_labels", [0, 1]))
        class_probabilities = {
            int(labels[i]): float(proba[i]) for i in range(min(len(labels), len(proba)))
        }

    return {
        "predicted_class": predicted,
        "predicted_label": artifact.get("label_meaning", {}).get(
            predicted, str(predicted)
        ),
        "confidence": confidence,
        "class_probabilities": class_probabilities,
        "model_name": artifact.get("model_name", "Unknown"),
    }
