"""
evaluate.py — Evaluate trained ML models and generate reports.

Provides functions for computing classification metrics, plotting diagnostic
charts (confusion matrix, ROC curves, feature importance, model comparison),
selecting the best model, and writing structured Markdown reports.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils import IMAGES_DIR, MODELS_DIR, REPORTS_DIR, setup_logger

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger: logging.Logger = setup_logger("evaluate")

METRIC_NAMES: List[str] = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
]


# ===================================================================
# Metric computation
# ===================================================================


def evaluate_model(
    model: Any,
    X_test: Any,
    y_test: Any,
    model_name: str,
    disease: str,
) -> Dict[str, Any]:
    """Compute classification metrics for a single trained model.

    Parameters
    ----------
    model : estimator
        A fitted scikit-learn estimator.
    X_test : array-like
        Test feature matrix.
    y_test : array-like
        True labels for the test set.
    model_name : str
        Human-readable model identifier (used in log messages).
    disease : str
        Disease identifier (used in log messages).

    Returns
    -------
    dict
        Dictionary with keys ``accuracy``, ``precision``, ``recall``,
        ``f1``, ``roc_auc``, ``y_pred``, and ``y_proba``.
    """

    y_pred = model.predict(X_test)

    # Probability estimates (for ROC / AUC)
    y_proba: Optional[np.ndarray] = None
    roc_auc_value: float = 0.0
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
        roc_auc_value = roc_auc_score(y_test, y_proba)
    except Exception:
        logger.warning(
            "[%s/%s] Could not compute ROC-AUC (predict_proba unavailable).",
            disease,
            model_name,
        )

    metrics: Dict[str, Any] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_value,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }

    logger.info(
        "[%s/%s] Accuracy=%.4f  Precision=%.4f  Recall=%.4f  "
        "F1=%.4f  ROC-AUC=%.4f",
        disease,
        model_name,
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        metrics["roc_auc"],
    )

    return metrics


# ===================================================================
# Plotting helpers
# ===================================================================


def generate_confusion_matrix(
    y_test: Any,
    y_pred: Any,
    model_name: str,
    disease: str,
) -> None:
    """Plot and save a confusion-matrix heatmap.

    Parameters
    ----------
    y_test : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    model_name : str
        Model identifier for the title / filename.
    disease : str
        Disease identifier for the title / filename.
    """

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {disease.title()} / {model_name}")

    out_path = IMAGES_DIR / f"{disease}_{model_name}_confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved confusion matrix → %s", out_path)


def generate_roc_curves(
    models_results: Dict[str, Dict[str, Any]],
    disease: str,
) -> None:
    """Plot ROC curves for all models on a single figure.

    Parameters
    ----------
    models_results : dict
        ``{model_name: metrics_dict}`` where each *metrics_dict* contains
        ``y_proba`` and associated true labels stored externally.
    disease : str
        Disease identifier.
    """

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))

    for model_name, metrics in models_results.items():
        y_proba = metrics.get("y_proba")
        y_test = metrics.get("y_test")
        if y_proba is None or y_test is None:
            logger.warning(
                "[%s/%s] Skipping ROC — no probability estimates.",
                disease,
                model_name,
            )
            continue

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc_value = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc_value:.4f})")

    # Diagonal reference line
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random (AUC = 0.50)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves — {disease.title()}")
    ax.legend(loc="lower right")

    out_path = IMAGES_DIR / f"{disease}_roc_curves.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved ROC curves → %s", out_path)


def generate_comparison_chart(
    all_metrics: Dict[str, Dict[str, Any]],
    disease: str,
) -> None:
    """Create a grouped bar chart comparing models across all metrics.

    Parameters
    ----------
    all_metrics : dict
        ``{model_name: metrics_dict}``.
    disease : str
        Disease identifier.
    """

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    model_names = list(all_metrics.keys())
    n_models = len(model_names)
    n_metrics = len(METRIC_NAMES)

    x = np.arange(n_metrics)
    bar_width = 0.8 / max(n_models, 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    for idx, model_name in enumerate(model_names):
        values = [all_metrics[model_name].get(m, 0.0) for m in METRIC_NAMES]
        offset = (idx - n_models / 2 + 0.5) * bar_width
        bars = ax.bar(x + offset, values, width=bar_width, label=model_name)

        # Annotate bar values
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").title() for m in METRIC_NAMES])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title(f"Model Comparison — {disease.title()}")
    ax.legend()

    out_path = IMAGES_DIR / f"{disease}_model_comparison.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved comparison chart → %s", out_path)


def generate_feature_importance(
    model: Any,
    feature_names: List[str],
    model_name: str,
    disease: str,
) -> None:
    """Plot feature importance as a horizontal bar chart.

    Extracts importances depending on estimator type:

    * **RandomForest** → ``feature_importances_``
    * **LogisticRegression** → ``abs(coef_)``
    * **SVM (linear kernel)** → ``abs(coef_)``; non-linear kernels are skipped.

    Parameters
    ----------
    model : estimator
        A fitted scikit-learn estimator.
    feature_names : list[str]
        Feature column names.
    model_name : str
        Model identifier.
    disease : str
        Disease identifier.
    """

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    importances: Optional[np.ndarray] = None

    if hasattr(model, "feature_importances_"):
        # RandomForestClassifier (and other tree-based models)
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        # LinearModel / SVM with linear kernel
        if model_name == "svm" and getattr(model, "kernel", None) != "linear":
            logger.info(
                "[%s/%s] Non-linear SVM — skipping feature importance.",
                disease,
                model_name,
            )
            return
        importances = np.abs(model.coef_).flatten()
    else:
        logger.info(
            "[%s/%s] Model has no importances attribute — skipping.",
            disease,
            model_name,
        )
        return

    # Sort descending
    sorted_idx = np.argsort(importances)
    sorted_importances = importances[sorted_idx]
    sorted_names = [feature_names[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(8, max(4, len(feature_names) * 0.35)))
    ax.barh(sorted_names, sorted_importances, color="steelblue")
    ax.set_xlabel("Importance")
    ax.set_title(f"Feature Importance — {disease.title()} / {model_name}")

    out_path = IMAGES_DIR / f"{disease}_{model_name}_feature_importance.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved feature importance → %s", out_path)


# ===================================================================
# Best-model selection
# ===================================================================


def select_best_model(
    all_metrics: Dict[str, Dict[str, Any]],
    disease: str,
) -> str:
    """Select the model with the highest F1 score and copy it as the best model.

    Parameters
    ----------
    all_metrics : dict
        ``{model_name: metrics_dict}``.
    disease : str
        Disease identifier.

    Returns
    -------
    str
        Name of the best model.
    """

    best_model_name: str = max(
        all_metrics, key=lambda m: all_metrics[m].get("f1", 0.0)
    )

    src_path = MODELS_DIR / f"{disease}_{best_model_name}.joblib"
    dst_path = MODELS_DIR / f"{disease}_best_model.joblib"

    if src_path.exists():
        shutil.copy2(src_path, dst_path)
        logger.info(
            "Best model for '%s': %s (F1=%.4f) → %s",
            disease,
            best_model_name,
            all_metrics[best_model_name]["f1"],
            dst_path,
        )
    else:
        logger.warning(
            "Model file %s not found — cannot copy as best model.", src_path
        )

    return best_model_name


# ===================================================================
# Orchestrators
# ===================================================================


def evaluate_all_models(
    disease: str,
    models_data: Dict[str, Any],
    X_test: Optional[Any] = None,
    y_test: Optional[Any] = None,
) -> Tuple[Dict[str, Dict[str, Any]], str]:
    """Evaluate every trained model, generate all plots, and pick the best.

    Supports two calling conventions:

    1. ``evaluate_all_models(disease, models_data)`` where *models_data*
       is ``{model_name: (trained_model, X_test, y_test)}``.
    2. ``evaluate_all_models(disease, models_data, X_test, y_test)`` where
       *models_data* is ``{model_name: (trained_model, X_test, y_test)}``
       and the shared *X_test* / *y_test* override per-model values.

    Parameters
    ----------
    disease : str
        Disease identifier.
    models_data : dict
        ``{model_name: (trained_model, X_test, y_test)}`` as returned by
        :func:`src.train.train_all_models`.
    X_test, y_test : array-like, optional
        Shared test data to use for all models.

    Returns
    -------
    Tuple[dict, str]
        ``(all_metrics, best_model_name)`` where *all_metrics* maps each
        model name to its metrics dictionary.
    """

    all_metrics: Dict[str, Dict[str, Any]] = {}
    roc_data: Dict[str, Dict[str, Any]] = {}

    for model_name, model_tuple in models_data.items():
        model = model_tuple[0]
        # Use shared X_test/y_test if provided, otherwise extract from tuple
        _X_test = X_test if X_test is not None else model_tuple[1]
        _y_test = y_test if y_test is not None else model_tuple[2]
        metrics = evaluate_model(model, _X_test, _y_test, model_name, disease)
        all_metrics[model_name] = metrics

        # Confusion matrix
        generate_confusion_matrix(
            _y_test, metrics["y_pred"], model_name, disease
        )

        # Collect data for combined ROC plot
        roc_data[model_name] = {
            "y_test": _y_test,
            "y_proba": metrics["y_proba"],
        }

        # Feature importance (needs feature names from X_test columns)
        feature_names: List[str] = (
            list(_X_test.columns)
            if hasattr(_X_test, "columns")
            else [f"feature_{i}" for i in range(_X_test.shape[1])]
        )
        generate_feature_importance(model, feature_names, model_name, disease)

    # Combined ROC curves
    generate_roc_curves(roc_data, disease)

    # Comparison chart (exclude non-numeric helper keys)
    chart_metrics: Dict[str, Dict[str, Any]] = {
        mn: {k: v for k, v in mv.items() if k in METRIC_NAMES}
        for mn, mv in all_metrics.items()
    }
    generate_comparison_chart(chart_metrics, disease)

    # Best-model selection
    best_model_name = select_best_model(chart_metrics, disease)

    return all_metrics, best_model_name


# ===================================================================
# Report generation
# ===================================================================


def generate_reports(
    disease: str,
    all_metrics: Dict[str, Dict[str, Any]],
    best_model_name: str,
    feature_names: List[str],
) -> None:
    """Generate Markdown evaluation reports in the ``reports/`` directory.

    Three files are produced:

    1. ``{disease}_model_comparison_report.md`` — tabular comparison.
    2. ``{disease}_evaluation_report.md`` — detailed narrative analysis.
    3. ``{disease}_feature_importance_report.md`` — feature-level rankings.

    Parameters
    ----------
    disease : str
        Disease identifier.
    all_metrics : dict
        ``{model_name: metrics_dict}`` (may include ``y_pred`` / ``y_proba``).
    best_model_name : str
        Name of the selected best model.
    feature_names : list[str]
        Ordered list of feature column names.
    """

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    _write_comparison_report(disease, all_metrics, best_model_name)
    _write_evaluation_report(disease, all_metrics, best_model_name)
    _write_feature_importance_report(disease, all_metrics, feature_names)
    _update_performance_summary(disease, all_metrics, best_model_name)


def _update_performance_summary(
    disease: str,
    all_metrics: Dict[str, Dict[str, Any]],
    best_model_name: str,
) -> None:
    """Update or create reports/model_performance_summary.csv with latest metrics."""
    csv_path = REPORTS_DIR / "model_performance_summary.csv"

    new_rows = []
    for model_name, metrics in all_metrics.items():
        new_rows.append({
            "Disease": disease.title(),
            "Model": model_name,
            "Accuracy": round(metrics.get("accuracy", 0.0), 4),
            "Precision": round(metrics.get("precision", 0.0), 4),
            "Recall": round(metrics.get("recall", 0.0), 4),
            "F1 Score": round(metrics.get("f1", 0.0), 4),
            "ROC-AUC": round(metrics.get("roc_auc", 0.0), 4),
            "Is Best Model": "Yes" if model_name == best_model_name else "No",
        })

    df_new = pd.DataFrame(new_rows)

    if csv_path.exists():
        try:
            df_old = pd.read_csv(csv_path)
            # Remove existing rows for this disease
            df_old = df_old[df_old["Disease"] != disease.title()]
            df_combined = pd.concat([df_old, df_new], ignore_index=True)
        except Exception:
            df_combined = df_new
    else:
        df_combined = df_new

    df_combined.to_csv(csv_path, index=False)
    logger.info("Updated performance summary CSV → %s", csv_path)


# ------------------------------------------------------------------
# Private helpers — individual report writers
# ------------------------------------------------------------------


def _write_comparison_report(
    disease: str,
    all_metrics: Dict[str, Dict[str, Any]],
    best_model_name: str,
) -> None:
    """Model comparison table in Markdown."""

    path = REPORTS_DIR / f"{disease}_model_comparison_report.md"

    lines: List[str] = [
        f"# {disease.title()} — Model Comparison Report\n",
        "## Performance Summary\n",
        "| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |",
        "|-------|----------|-----------|--------|----------|---------|",
    ]

    for model_name, metrics in all_metrics.items():
        lines.append(
            f"| {model_name} "
            f"| {metrics.get('accuracy', 0):.4f} "
            f"| {metrics.get('precision', 0):.4f} "
            f"| {metrics.get('recall', 0):.4f} "
            f"| {metrics.get('f1', 0):.4f} "
            f"| {metrics.get('roc_auc', 0):.4f} |"
        )

    lines.append("")
    lines.append(f"**Best model (by F1):** `{best_model_name}`\n")
    lines.append(
        f"![Model Comparison](../images/{disease}_model_comparison.png)\n"
    )

    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved comparison report → %s", path)


def _write_evaluation_report(
    disease: str,
    all_metrics: Dict[str, Dict[str, Any]],
    best_model_name: str,
) -> None:
    """Detailed evaluation narrative with embedded images."""

    path = REPORTS_DIR / f"{disease}_evaluation_report.md"

    lines: List[str] = [
        f"# {disease.title()} — Detailed Evaluation Report\n",
        "## Overview\n",
        f"This report evaluates **{len(all_metrics)} models** trained for "
        f"**{disease}** prediction and selects the best performer.\n",
        "---\n",
    ]

    for model_name, metrics in all_metrics.items():
        lines.append(f"## {model_name}\n")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        for m in METRIC_NAMES:
            lines.append(
                f"| {m.replace('_', ' ').title()} "
                f"| {metrics.get(m, 0):.4f} |"
            )
        lines.append("")
        lines.append(
            f"![Confusion Matrix]"
            f"(../images/{disease}_{model_name}_confusion_matrix.png)\n"
        )
        feat_img = (
            IMAGES_DIR / f"{disease}_{model_name}_feature_importance.png"
        )
        if feat_img.exists():
            lines.append(
                f"![Feature Importance]"
                f"(../images/{disease}_{model_name}_feature_importance.png)\n"
            )
        lines.append("---\n")

    lines.append("## ROC Curves\n")
    lines.append(f"![ROC Curves](../images/{disease}_roc_curves.png)\n")

    lines.append("## Observations\n")
    best_f1 = all_metrics[best_model_name].get("f1", 0)
    lines.append(
        f"- The **{best_model_name}** model achieved the highest F1 score "
        f"of **{best_f1:.4f}** and has been selected as the production model.\n"
    )
    lines.append(
        "- Confusion matrices above show per-model error distributions.\n"
    )
    lines.append(
        "- ROC curves compare discrimination ability across all models.\n"
    )

    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved evaluation report → %s", path)


def _write_feature_importance_report(
    disease: str,
    all_metrics: Dict[str, Dict[str, Any]],
    feature_names: List[str],
) -> None:
    """Feature importance rankings report."""

    path = REPORTS_DIR / f"{disease}_feature_importance_report.md"

    lines: List[str] = [
        f"# {disease.title()} — Feature Importance Report\n",
        "## Features Used\n",
        "| # | Feature |",
        "|---|---------|",
    ]
    for idx, feat in enumerate(feature_names, 1):
        lines.append(f"| {idx} | {feat} |")

    lines.append("")

    for model_name in all_metrics:
        img_path = (
            IMAGES_DIR / f"{disease}_{model_name}_feature_importance.png"
        )
        if img_path.exists():
            lines.append(f"## {model_name}\n")
            lines.append(
                f"![{model_name} Feature Importance]"
                f"(../images/{disease}_{model_name}_feature_importance.png)\n"
            )

    lines.append("## Observations\n")
    lines.append(
        "- Feature importance rankings vary across model families.  "
        "Tree-based models expose native importances while linear models "
        "use absolute coefficient magnitudes as a proxy.\n"
    )
    lines.append(
        "- Non-linear SVM kernels do not provide direct feature-level "
        "importances and are therefore omitted.\n"
    )

    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved feature importance report → %s", path)
