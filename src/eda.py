"""EDA module: generates the dataset visualisations saved to ``reports/figures/``.

All charts are produced from the actual dataset - nothing is fabricated.
The same styling helpers are reused by the Streamlit application so the
product keeps a single, consistent visual language.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_preprocessing import (
    FIGURES_DIR,
    SMOKING_ORDER,
    GENDER_ORDER,
    TARGET_COLUMN,
    encode_categoricals_for_correlation,
)

# ---- Design tokens (shared by the whole product) ---------------------------
ACCENT = "#0E8388"
ACCENT_DARK = "#0B6B6F"
NAVY = "#0E2A38"
MUTED = "#5B6B74"
RED = "#C14953"
GOLD = "#E3A857"
GRAY = "#8DA2A8"
LIGHT = "#DDEBEE"

PALETTE = [ACCENT, GOLD, RED, MUTED, GRAY, ACCENT_DARK]

FIGURE_DPI = 140


def setup_plot_style() -> None:
    """Apply the consistent seaborn/matplotlib theme used everywhere."""
    sns.set_theme(
        style="whitegrid",
        palette=PALETTE,
        rc={
            "figure.dpi": FIGURE_DPI,
            "savefig.dpi": FIGURE_DPI,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.labelcolor": NAVY,
            "axes.edgecolor": "#DDE4E8",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#E7EDF1",
            "grid.linewidth": 0.8,
            "text.color": NAVY,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.family": "Segoe UI",
            "font.size": 10,
        },
    )


def save_figure(fig, name: str, folder: Path = FIGURES_DIR) -> Path:
    """Save a figure as a high-res PNG and close it."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Individual charts
# ---------------------------------------------------------------------------
def plot_target_distribution(df: pd.DataFrame) -> matplotlib.figure.Figure:
    setup_plot_style()
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = [f"{k} - {LABEL(k)}" for k in counts.index]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(labels, counts.values, color=[ACCENT, RED], width=0.55, zorder=3)
    ax.bar_label(bars, padding=3, fontsize=10, fontweight="bold", color=NAVY)
    ax.set_title("Diabetes Target Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Records")
    ax.set_ylim(0, counts.max() * 1.12)
    return fig


def LABEL(v):
    return {0: "No Diabetes", 1: "Diabetes"}.get(int(v), str(v))


def plot_numeric_distribution(
    df: pd.DataFrame, column: str, title: str, xlabel: str
) -> matplotlib.figure.Figure:
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    data = df[column].dropna()
    sns.histplot(data, kde=True, color=ACCENT, ax=ax, bins=40, stat="count", edgecolor="white", linewidth=0.4)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    return fig


def plot_categorical_distribution(df: pd.DataFrame) -> matplotlib.figure.Figure:
    setup_plot_style()
    cats = ["gender", "smoking_history", "hypertension", "heart_disease"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, col in zip(axes.ravel(), cats):
        order = None
        if col == "gender":
            order = GENDER_ORDER
        elif col == "smoking_history":
            order = SMOKING_ORDER
        sns.countplot(
            data=df,
            x=col,
            hue=TARGET_COLUMN,
            palette=[ACCENT, RED],
            order=order,
            ax=ax,
            legend=False,
        )
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel("")
        ax.set_ylabel("Count")
        if col in ("hypertension", "heart_disease"):
            ax.set_xticks(ax.get_xticks())
            ax.set_xticklabels(["No", "Yes"])
        for container in ax.containers:
            ax.bar_label(container, fontsize=7, padding=1)
        ax.tick_params(axis="x", rotation=12)
    fig.suptitle("Categorical Features vs Diabetes Status", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> matplotlib.figure.Figure:
    setup_plot_style()
    enc = encode_categoricals_for_correlation(df)
    corr = enc.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6.2))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdYlBu_r",
        center=0,
        linewidths=0.6,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
        annot_kws={"fontsize": 8},
    )
    ax.set_title("Feature Correlation Heatmap")
    return fig


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame, folder: Path = FIGURES_DIR) -> list[Path]:
    """Generate every dataset figure and return the list of saved files."""
    folder.mkdir(parents=True, exist_ok=True)
    saved = []

    saved.append(save_figure(plot_target_distribution(df), "target_distribution.png", folder))

    for col, title, xlabel in [
        ("age", "Age Distribution", "Age (years)"),
        ("bmi", "BMI Distribution", "Body Mass Index (kg/m2)"),
        ("blood_glucose_level", "Blood Glucose Distribution", "Blood Glucose Level (mg/dL)"),
        ("HbA1c_level", "HbA1c Distribution", "HbA1c Level (%)"),
    ]:
        saved.append(
            save_figure(
                plot_numeric_distribution(df, col, title, xlabel),
                f"{col}_distribution.png",
                folder,
            )
        )

    saved.append(save_figure(plot_categorical_distribution(df), "categorical_distribution.png", folder))
    saved.append(save_figure(plot_correlation_heatmap(df), "correlation_heatmap.png", folder))
    return saved
