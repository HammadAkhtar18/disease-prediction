"""
utils.py — Shared utilities for the Disease Prediction System.

Provides project-wide constants, directory helpers, logging setup,
dataset downloading, and disease-specific configuration accessors.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd

# ──────────────────────────── Path Constants ────────────────────────────────

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
"""Absolute path to the project root directory."""

DATASETS_DIR: Path = PROJECT_ROOT / "datasets"
"""Directory that holds raw / downloaded CSV datasets."""

MODELS_DIR: Path = PROJECT_ROOT / "models"
"""Directory that holds trained model artefacts and scalers."""

IMAGES_DIR: Path = PROJECT_ROOT / "images"
"""Directory that holds EDA plots and evaluation figures."""

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
"""Directory that holds generated analysis reports."""

# ──────────────────────────── ML Constants ──────────────────────────────────

RANDOM_STATE: int = 42
"""Global random seed used for reproducibility across all experiments."""

TEST_SIZE: float = 0.2
"""Fraction of the dataset reserved for the test set."""

# ──────────────────────────── Feature Lists ─────────────────────────────────

DIABETES_FEATURES: List[str] = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
"""Feature column names for the Pima Indians Diabetes dataset."""

HEART_FEATURES: List[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
"""Feature column names for the Cleveland Heart Disease dataset."""

DIABETES_TARGET: str = "Outcome"
"""Target column name for the diabetes dataset."""

HEART_TARGET: str = "target"
"""Target column name for the heart-disease dataset."""

# ──────────────────────────── Dataset URLs ──────────────────────────────────

_DIABETES_URL: str = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "pima-indians-diabetes.data.csv"
)

_HEART_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)


# ──────────────────────────── Helper Functions ──────────────────────────────


def ensure_dirs() -> None:
    """Create all required project directories if they do not already exist.

    Directories created:
        * ``datasets/``
        * ``models/``
        * ``images/``
        * ``reports/``
    """
    for directory in (DATASETS_DIR, MODELS_DIR, IMAGES_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logger(name: str) -> logging.Logger:
    """Return a configured :class:`logging.Logger` for the given *name*.

    Parameters
    ----------
    name : str
        Logical name for the logger (e.g. ``"preprocessing"``).

    Returns
    -------
    logging.Logger
        Logger instance with a ``StreamHandler`` writing to *stdout* at
        the ``INFO`` level.  If the logger already has handlers (e.g. when
        called multiple times), no duplicate handler is added.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s — %(name)s — %(levelname)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def download_datasets() -> None:
    """Download the diabetes and heart-disease CSV datasets.

    * **Diabetes** — Pima Indians Diabetes dataset (768 rows, 9 columns).
    * **Heart** — Cleveland Heart Disease dataset (303 rows, 14 columns).

    Files are saved to :pydata:`DATASETS_DIR`.  If a file already exists it
    is overwritten so that a fresh copy is always available.

    Raises
    ------
    Exception
        Any network or I/O error is caught, logged, and re-raised so
        callers can decide how to proceed.
    """
    logger = setup_logger("download")
    ensure_dirs()

    # ── Diabetes dataset ────────────────────────────────────────────────
    diabetes_path: Path = DATASETS_DIR / "diabetes.csv"
    try:
        logger.info("Downloading Pima Indians Diabetes dataset …")
        diabetes_columns: List[str] = DIABETES_FEATURES + [DIABETES_TARGET]
        df_diabetes: pd.DataFrame = pd.read_csv(
            _DIABETES_URL, header=None, names=diabetes_columns
        )
        df_diabetes.to_csv(diabetes_path, index=False)
        logger.info(
            "Diabetes dataset saved to %s  (%d rows, %d cols)",
            diabetes_path,
            len(df_diabetes),
            len(df_diabetes.columns),
        )
    except Exception:
        logger.exception("Failed to download the diabetes dataset.")
        raise

    # ── Heart-disease dataset ───────────────────────────────────────────
    heart_path: Path = DATASETS_DIR / "heart.csv"
    try:
        logger.info("Downloading Cleveland Heart Disease dataset …")
        heart_columns: List[str] = HEART_FEATURES + [HEART_TARGET]
        df_heart: pd.DataFrame = pd.read_csv(
            _HEART_URL, header=None, names=heart_columns, na_values="?"
        )
        df_heart.to_csv(heart_path, index=False)
        logger.info(
            "Heart disease dataset saved to %s  (%d rows, %d cols)",
            heart_path,
            len(df_heart),
            len(df_heart.columns),
        )
    except Exception:
        logger.exception("Failed to download the heart-disease dataset.")
        raise

    logger.info("All datasets downloaded successfully.")


# ──────────────────────────── Config Accessors ──────────────────────────────


def get_model_names() -> List[str]:
    """Return the canonical list of model identifiers used in experiments.

    Returns
    -------
    list[str]
        ``['logistic_regression', 'random_forest', 'svm']``
    """
    return ["logistic_regression", "random_forest", "svm"]


def get_disease_config(disease: str) -> Dict[str, object]:
    """Return a configuration dictionary for the requested *disease*.

    Parameters
    ----------
    disease : str
        Either ``'diabetes'`` or ``'heart'`` (case-insensitive).

    Returns
    -------
    dict[str, object]
        Keys:

        * ``features`` — list of feature column names.
        * ``target`` — name of the target column.
        * ``display_name`` — human-readable disease name.

    Raises
    ------
    ValueError
        If *disease* is not one of the supported values.
    """
    disease_lower: str = disease.strip().lower()

    configs: Dict[str, Dict[str, object]] = {
        "diabetes": {
            "features": DIABETES_FEATURES,
            "target": DIABETES_TARGET,
            "display_name": "Diabetes",
        },
        "heart": {
            "features": HEART_FEATURES,
            "target": HEART_TARGET,
            "display_name": "Heart Disease",
        },
    }

    if disease_lower not in configs:
        supported = ", ".join(sorted(configs.keys()))
        raise ValueError(
            f"Unknown disease '{disease}'. Supported values: {supported}"
        )

    return configs[disease_lower]
