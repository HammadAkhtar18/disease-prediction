"""
train.py — Train ML models for Disease Prediction System.

Provides helpers to instantiate models with hyperparameter grids, perform
GridSearchCV-based training, and orchestrate the full training pipeline for
every supported disease.

Can be executed standalone (``python src/train.py``) or called from
``main.py`` with pre-processed data.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

from src.preprocessing import preprocess_data
from src.utils import (
    MODELS_DIR,
    download_datasets,
    ensure_dirs,
    get_model_names,
    setup_logger,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger: logging.Logger = setup_logger("train")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SUPPORTED_MODELS = ("logistic_regression", "random_forest", "svm")
SUPPORTED_DISEASES = ("diabetes", "heart")


# ===================================================================
# Public API
# ===================================================================


def get_model_and_params(model_name: str) -> Tuple[Any, Dict[str, Any]]:
    """Return an untrained model instance and its hyperparameter grid.

    Parameters
    ----------
    model_name : str
        One of ``'logistic_regression'``, ``'random_forest'``, or ``'svm'``.

    Returns
    -------
    Tuple[estimator, dict]
        A scikit-learn estimator and the parameter grid for
        :class:`~sklearn.model_selection.GridSearchCV`.

    Raises
    ------
    ValueError
        If *model_name* is not one of the supported models.
    """

    if model_name == "logistic_regression":
        model = LogisticRegression(max_iter=1000, random_state=42)
        params: Dict[str, Any] = {
            "C": [0.01, 0.1, 1, 10],
            "solver": ["lbfgs", "liblinear"],
        }
    elif model_name == "random_forest":
        model = RandomForestClassifier(random_state=42)
        params = {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 20, None],
            "min_samples_split": [2, 5],
        }
    elif model_name == "svm":
        model = SVC(probability=True, random_state=42)
        params = {
            "C": [0.1, 1, 10],
            "kernel": ["rbf", "linear"],
            "gamma": ["scale", "auto"],
        }
    else:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Supported models: {SUPPORTED_MODELS}"
        )

    return model, params


def train_model(
    model_name: str,
    X_train: Any,
    y_train: Any,
) -> Any:
    """Train a single model with exhaustive grid-search cross-validation.

    Parameters
    ----------
    model_name : str
        Name of the model (see :func:`get_model_and_params`).
    X_train : array-like
        Training feature matrix.
    y_train : array-like
        Training target vector.

    Returns
    -------
    estimator
        The best estimator found by :class:`~sklearn.model_selection.GridSearchCV`.
    """

    logger.info("Training '%s' …", model_name)
    model, param_grid = get_model_and_params(model_name)

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)

    logger.info(
        "[%s] Best params : %s", model_name, grid_search.best_params_
    )
    logger.info(
        "[%s] Best CV F1  : %.4f", model_name, grid_search.best_score_
    )

    return grid_search.best_estimator_


def train_all_models(
    disease: str,
    X_train: Optional[Any] = None,
    X_test: Optional[Any] = None,
    y_train: Optional[Any] = None,
    y_test: Optional[Any] = None,
) -> Dict[str, Tuple[Any, Any, Any]]:
    """Train every model for the specified disease and persist them to disk.

    This function supports two modes:

    1. **Standalone mode** — called with only *disease*; it will invoke
       :func:`preprocess_data` internally to obtain the split data.
    2. **Orchestrated mode** — called with all five arguments from
       ``main.py`` which has already preprocessed the data.

    Parameters
    ----------
    disease : str
        Disease identifier (e.g. ``'diabetes'`` or ``'heart'``).
    X_train, X_test : array-like, optional
        Training / test feature matrices.
    y_train, y_test : array-like, optional
        Training / test target vectors.

    Returns
    -------
    Dict[str, Tuple[estimator, array-like, array-like]]
        Mapping of ``{model_name: (trained_model, X_test, y_test)}``.
    """

    logger.info("=" * 60)
    logger.info("Starting training pipeline for '%s'", disease)
    logger.info("=" * 60)

    # If pre-processed data is not provided, run preprocessing here
    if X_train is None or y_train is None:
        X_train, X_test, y_train, y_test, _scaler = preprocess_data(disease)

    results: Dict[str, Tuple[Any, Any, Any]] = {}

    for model_name in SUPPORTED_MODELS:
        try:
            trained_model = train_model(model_name, X_train, y_train)

            # Persist the trained model
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            model_path = MODELS_DIR / f"{disease}_{model_name}.joblib"
            joblib.dump(trained_model, model_path)
            logger.info("Saved model → %s", model_path)

            results[model_name] = (trained_model, X_test, y_test)

        except Exception:
            logger.exception(
                "Failed to train '%s' for disease '%s'",
                model_name,
                disease,
            )

    return results


# ===================================================================
# CLI entry-point
# ===================================================================

if __name__ == "__main__":
    ensure_dirs()
    download_datasets()

    all_results: Dict[str, Dict[str, Tuple[Any, Any, Any]]] = {}

    for _disease in SUPPORTED_DISEASES:
        all_results[_disease] = train_all_models(_disease)

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    for _disease, models_data in all_results.items():
        print(f"\n  Disease: {_disease}")
        for _model_name, (_model, _X_test, _y_test) in models_data.items():
            print(f"    ✓ {_model_name:25s}  (test samples: {len(_y_test)})")
    print("=" * 60)
