"""Data loading, cleaning and preprocessing utilities.

This module centralises the dataset contract used by both the training
pipeline (``train_model.py``) and the Streamlit application (``app.py``).
It never invents columns: every feature referenced here is validated
against the actual CSV that ships inside ``data/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---------------------------------------------------------------------------
# Dataset contract
# ---------------------------------------------------------------------------
TARGET_COLUMN = "diabetes"

NUMERIC_FEATURES = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
CATEGORICAL_FEATURES = ["gender", "smoking_history"]
BINARY_FEATURES = ["hypertension", "heart_disease"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

LABEL_MEANING = {0: "No Diabetes", 1: "Diabetes"}

SMOKING_ORDER = ["never", "No Info", "former", "ever", "current", "not current"]
GENDER_ORDER = ["Female", "Male", "Other"]


def get_dataset_path() -> Path | None:
    """Locate the dataset CSV inside ``data/``.

    Preferred names are checked first, then any single CSV in the folder.
    Returns ``None`` when no dataset is present.
    """
    preferred = [DATA_DIR / "diabetes_dataset.csv", DATA_DIR / "actual_dataset.csv"]
    for candidate in preferred:
        if candidate.exists():
            return candidate
    csvs = sorted(DATA_DIR.glob("*.csv"))
    return csvs[0] if csvs else None


def load_dataset() -> pd.DataFrame:
    """Load the dataset or raise a friendly ``FileNotFoundError``."""
    path = get_dataset_path()
    if path is None:
        raise FileNotFoundError(
            "Dataset not found. Place a CSV file inside the 'data/' directory "
            "and re-run the training script."
        )
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: drop duplicates and normalise dtypes."""
    df = df.copy()
    df = df.drop_duplicates().reset_index(drop=True)
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype(str)
    for col in BINARY_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").astype(int)
    return df


def missing_columns(df: pd.DataFrame) -> list[str]:
    """Return the expected columns that are absent from the CSV."""
    expected = list(FEATURES) + [TARGET_COLUMN]
    return [c for c in expected if c not in df.columns]


def build_preprocessor() -> ColumnTransformer:
    """Build the reusable pre-processing pipeline.

    - Numeric features: median imputation + standard scaling.
    - Categorical features: most-frequent imputation + one-hot encoding.
    - Binary flags: passed through untouched.

    Fitting happens on the training split only (no data leakage), and the
    fitted object is saved together with the model.
    """
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first"),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
        ]
    )


def describe_dataset(df: pd.DataFrame) -> dict:
    """Compute a small set of summary statistics used across the app."""
    missing = int(df.isna().sum().sum())
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": missing,
        "duplicate_rows": int(df.duplicated().sum()),
        "target_name": TARGET_COLUMN,
        "target_distribution": df[TARGET_COLUMN].value_counts().sort_index().to_dict()
        if TARGET_COLUMN in df.columns
        else {},
    }


def encode_categoricals_for_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Return a numeric-encoded copy of the dataset for correlation analysis."""
    out = df.copy()
    if "gender" in out.columns:
        out["gender"] = out["gender"].map(
            {g: i for i, g in enumerate(GENDER_ORDER)}
        ).fillna(len(GENDER_ORDER))
    if "smoking_history" in out.columns:
        out["smoking_history"] = out["smoking_history"].map(
            {s: i for i, s in enumerate(SMOKING_ORDER)}
        ).fillna(len(SMOKING_ORDER))
    return out
