"""Train, evaluate and persist the best diabetes-risk classification model.

Usage:
    python src/train_model.py

Outputs:
    models/best_model.pkl          - fitted pipeline + metadata
    reports/model_results.csv      - per-model comparison table
    reports/feature_importance.csv - Random Forest feature importances
    reports/training_summary.json  - selection summary
    reports/figures/*.png          - all EDA and model figures
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_preprocessing import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
    FIGURES_DIR,
    LABEL_MEANING,
    MODELS_DIR,
    NUMERIC_FEATURES,
    REPORTS_DIR,
    TARGET_COLUMN,
    build_preprocessor,
    clean_data,
    load_dataset,
)
from src.eda import ACCENT, ACCENT_DARK, GOLD, GRAY, MUTED, NAVY, RED, setup_plot_style, save_figure
from src.evaluate_model import build_results_dataframe, evaluate_binary_model, selection_score

RANDOM_STATE = 42
TEST_SIZE = 0.2
SVM_SUBSET = 30_000  # computational cap for the RBF SVM (documented, not hidden)

MODELS: dict[str, object] = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
    ),
    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced", random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Support Vector Machine": CalibratedClassifierCV(
        estimator=SVC(
            kernel="rbf", C=1.0, class_weight="balanced", random_state=RANDOM_STATE, cache_size=500
        ),
        method="sigmoid",
        ensemble=False,
    ),
}


def prepare_training_data(df: pd.DataFrame):
    """Clean and split the data (stratified, fixed seed)."""
    df = clean_data(df)
    X = df[FEATURES]
    y = df[TARGET_COLUMN].astype(int)
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def fit_models(X_train, y_train):
    """Fit every model and return (records, pipelines)."""
    records, pipelines = [], {}
    for name, clf in MODELS.items():
        X_fit, y_fit = X_train, y_train
        training_samples = len(X_fit)
        subset_note = ""
        if name == "Support Vector Machine" and len(X_fit) > SVM_SUBSET:
            fraction = (len(X_fit) - SVM_SUBSET) / len(X_fit)
            X_fit, _, y_fit, _ = train_test_split(
                X_fit, y_fit, test_size=fraction, random_state=RANDOM_STATE, stratify=y_fit
            )
            training_samples = len(X_fit)
            subset_note = f"stratified subset of {training_samples:,} rows"

        print(f"[{time.strftime('%H:%M:%S')}] Training: {name} ({training_samples:,} samples)")
        pipeline = Pipeline(
            [("preprocessor", build_preprocessor()), ("classifier", clf)]
        )
        started = time.time()
        pipeline.fit(X_fit, y_fit)
        elapsed = time.time() - started

        records.append(
            {
                "name": name,
                "pipeline": pipeline,
                "training_samples": training_samples,
                "subset_note": subset_note,
                "fit_seconds": round(elapsed, 1),
            }
        )
        pipelines[name] = pipeline
        print(f"    fitted in {elapsed:.1f}s")
    return records, pipelines


def main() -> None:
    setup_plot_style()
    for folder in (MODELS_DIR, FIGURES_DIR, REPORTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("CLINICAL PATIENT DIAGNOSTIC RISK ASSESSOR - MODEL TRAINING")
    print("=" * 70)

    # 1. Data -------------------------------------------------------------
    print("\n[1/6] Loading dataset ...")
    df = load_dataset()
    print(f"       {df.shape[0]:,} rows x {df.shape[1]} columns -> {TARGET_COLUMN!r} target")
    X_train, X_test, y_train, y_test = prepare_training_data(df)
    print(f"       train: {len(X_train):,} | test: {len(X_test):,}")

    # 2. Train -------------------------------------------------------------
    print("\n[2/6] Training 5 classification models ...")
    records, pipelines = fit_models(X_train, y_train)

    # 3. Evaluate ----------------------------------------------------------
    print("\n[3/6] Evaluating on the held-out test set ...")
    for rec in records:
        rec["metrics"] = evaluate_binary_model(rec["pipeline"], X_test, y_test)
        print(
            f"  {rec['name']:<22} acc={rec['metrics']['Accuracy']:.4f}  "
            f"prec={rec['metrics']['Precision']:.4f}  rec={rec['metrics']['Recall']:.4f}  "
            f"f1={rec['metrics']['F1-Score']:.4f}  auc={rec['metrics']['ROC-AUC']:.4f}"
        )

    results_df = build_results_dataframe(records)
    results_df = results_df.sort_values("Selection Score", ascending=False).reset_index(drop=True)
    results_path = REPORTS_DIR / "model_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\n       comparison table saved -> {results_path}")

    # 4. Select best -------------------------------------------------------
    print("\n[4/6] Selecting best model (recall-first scoring) ...")
    best_row = results_df.iloc[0]
    best_name = best_row["Model"]
    best_record = next(r for r in records if r["name"] == best_name)
    print(f"       Best model: {best_name}  (score={best_row['Selection Score']:.4f})")

    # 5. Feature importance (Random Forest) --------------------------------
    print("\n[5/6] Extracting Random Forest feature importance ...")
    rf_pipeline = pipelines["Random Forest"]
    rf_importances = rf_pipeline.named_steps["classifier"].feature_importances_
    feature_names = rf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    importance_df = pd.DataFrame(
        {"Feature": feature_names, "Importance": rf_importances}
    ).sort_values("Importance", ascending=False)
    importance_path = REPORTS_DIR / "feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)
    print(f"       feature importance saved -> {importance_path}")

    # 6. Persist -----------------------------------------------------------
    print("\n[6/6] Saving model artifact and figures ...")
    artifact = {
        "model_name": best_name,
        "pipeline": best_record["pipeline"],
        "features": list(FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "binary_features": list(BINARY_FEATURES),
        "target_column": TARGET_COLUMN,
        "label_meaning": LABEL_MEANING,
        "feature_dtypes": {col: str(X_train[col].dtype) for col in FEATURES},
        "class_labels": sorted(set(int(v) for v in y_train.unique())),
        "metrics": {
            k: v
            for k, v in best_record["metrics"].items()
            if k not in ("confusion_matrix", "y_pred", "y_prob")
        },
        "selection_score": float(best_row["Selection Score"]),
        "training_samples": int(best_record["training_samples"]),
        "subset_note": best_record.get("subset_note", ""),
        "fit_seconds": best_record.get("fit_seconds"),
        "sklearn_version": __import__("sklearn").__version__,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "feature_importance": {
            str(k): float(v) for k, v in zip(feature_names, rf_importances)
        },
    }
    model_path = MODELS_DIR / "best_model.pkl"
    joblib.dump(artifact, model_path)
    print(f"       best model saved -> {model_path}")

    summary = {
        "best_model": best_name,
        "selection_score": float(best_row["Selection Score"]),
        "why_selected": (
            "Highest combined selection score; the score weights Recall most "
            "heavily (35%) because missing a diabetic patient is the costliest "
            "error in this healthcare setting, then Precision (25%), F1 (20%), "
            "ROC-AUC (10%) and Accuracy (10%)."
        ),
        "metrics": artifact["metrics"],
        "all_models": results_df.to_dict(orient="records"),
    }
    summary_path = REPORTS_DIR / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"       training summary saved -> {summary_path}")

    # Figures --------------------------------------------------------------
    print("\nGenerating figures ...")
    from src.eda import run_eda

    run_eda(df, FIGURES_DIR)

    # Model comparison bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    x = np.arange(len(results_df))
    width = 0.15
    colors = [ACCENT, GOLD, RED, MUTED, ACCENT_DARK]
    for i, col in enumerate(metric_cols):
        vals = results_df[col].values
        bars = ax.bar(x + i * width, vals, width, label=col, color=colors[i], zorder=3)
        ax.bar_label(bars, fmt="%.3f", fontsize=6.5, padding=1, color=NAVY)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results_df["Model"], rotation=18, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.set_ylim(0, 1.12)
    ax.legend(ncol=5, fontsize=9, frameon=False)
    fig.tight_layout()
    save_figure(fig, "model_comparison.png")

    # Confusion matrix of best model
    cm = best_record["metrics"]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"],
        ax=ax,
        annot_kws={"fontsize": 13},
        linewidths=1,
    )
    ax.set_title(f"Confusion Matrix - {best_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    save_figure(fig, "confusion_matrix_best.png")

    # ROC curve of best model
    fpr, tpr, _ = _roc_curve(y_test, best_record["metrics"]["y_prob"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color=GRAY, lw=1.2, label="Random chance")
    ax.plot(
        fpr,
        tpr,
        color=ACCENT,
        lw=2.4,
        label=f"ROC (AUC = {best_record['metrics']['ROC-AUC']:.3f})",
    )
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve - {best_name}")
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    save_figure(fig, "roc_curve_best.png")

    # Feature importance (Random Forest)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    top = importance_df.head(12)[::-1]
    ax.barh(top["Feature"], top["Importance"], color=ACCENT, zorder=3, height=0.62)
    ax.set_title("Random Forest Feature Importance (Top 12)")
    ax.set_xlabel("Importance")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()
    save_figure(fig, "feature_importance.png")

    print("\nDone. Results summary:")
    print(results_df.to_string(index=False))


def _roc_curve(y_true, y_prob, pos_label=1):
    from sklearn.metrics import roc_curve as _rf

    fpr, tpr, _ = _rf(y_true, y_prob, pos_label=pos_label)
    return fpr, tpr, None


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 - friendly top-level handler
        print(f"\nERROR during training: {type(exc).__name__}: {exc}")
        sys.exit(1)
