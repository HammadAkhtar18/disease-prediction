"""
preprocessing.py — Data loading, cleaning, EDA, and preprocessing pipeline.

This module orchestrates every step from raw CSV to model-ready NumPy arrays:
loading, missing-value imputation, outlier capping, exploratory-data-analysis
figure generation, feature scaling, train/test splitting, and SMOTE
oversampling.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils import (
    DATASETS_DIR,
    IMAGES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    ensure_dirs,
    get_disease_config,
    setup_logger,
)

# Use a non-interactive backend so figures are saved without a GUI window.
matplotlib.use("Agg")

logger: logging.Logger = setup_logger("preprocessing")


# ──────────────────────────────────────────────────────────────────────────────
# 1.  Dataset Loading
# ──────────────────────────────────────────────────────────────────────────────


def load_dataset(disease: str) -> pd.DataFrame:
    """Load a raw CSV dataset for the specified disease.

    Parameters
    ----------
    disease : str
        ``'diabetes'`` or ``'heart'`` (case-insensitive).

    Returns
    -------
    pd.DataFrame
        The loaded dataframe.  For heart disease the following additional
        clean-up is applied automatically:

        * ``'?'`` tokens are replaced with ``NaN``.
        * All columns are coerced to numeric types.
        * The target column is binarised (0 stays 0, values 1–4 become 1).

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist in ``datasets/``.
    ValueError
        If *disease* is not a supported value.
    """
    config = get_disease_config(disease)
    disease_lower: str = disease.strip().lower()

    file_path = DATASETS_DIR / f"{disease_lower}.csv"
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {file_path}. "
            "Run utils.download_datasets() first."
        )

    logger.info("Loading %s dataset from %s …", config["display_name"], file_path)
    df: pd.DataFrame = pd.read_csv(file_path)

    # ── Heart-disease specific cleaning ──────────────────────────────────
    if disease_lower == "heart":
        df.replace("?", np.nan, inplace=True)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        target_col: str = str(config["target"])
        # Binarise: 0 → 0, 1-4 → 1
        df[target_col] = (df[target_col] > 0).astype(int)
        logger.info(
            "Heart-disease target binarised (0 vs 1–4). "
            "Class counts:\n%s",
            df[target_col].value_counts().to_string(),
        )

    logger.info(
        "Dataset loaded — shape: %s, columns: %s",
        df.shape,
        list(df.columns),
    )
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 2.  Missing-Value Handling
# ──────────────────────────────────────────────────────────────────────────────


def handle_missing_values(df: pd.DataFrame, disease: str) -> pd.DataFrame:
    """Impute missing / implausible values with column medians.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe (modified **in-place** and also returned).
    disease : str
        ``'diabetes'`` or ``'heart'``.

    Returns
    -------
    pd.DataFrame
        The dataframe with missing values imputed.

    Notes
    -----
    * **Diabetes**: Columns ``Glucose``, ``BloodPressure``, ``SkinThickness``,
      ``Insulin``, and ``BMI`` cannot realistically be zero.  Zeros in those
      columns are first replaced with ``NaN``, then imputed with the column
      median.
    * **Heart**: Any remaining ``NaN`` values in numeric columns are imputed
      with the respective column median.
    """
    disease_lower: str = disease.strip().lower()
    df = df.copy()

    if disease_lower == "diabetes":
        zero_invalid_cols: List[str] = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
        ]
        for col in zero_invalid_cols:
            if col in df.columns:
                n_zeros = (df[col] == 0).sum()
                if n_zeros > 0:
                    logger.info(
                        "Diabetes — replacing %d zeros in '%s' with NaN",
                        n_zeros,
                        col,
                    )
                    df[col] = df[col].replace(0, np.nan)

    # Median imputation for all numeric NaNs
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        n_missing: int = int(df[col].isna().sum())
        if n_missing > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            logger.info(
                "Imputed %d missing values in '%s' with median %.4f",
                n_missing,
                col,
                median_val,
            )

    logger.info("Missing-value handling complete. Remaining NaNs: %d", df.isna().sum().sum())
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 3.  Outlier Detection & Capping (IQR)
# ──────────────────────────────────────────────────────────────────────────────


def detect_and_handle_outliers(
    df: pd.DataFrame, columns: List[str]
) -> pd.DataFrame:
    """Cap outliers using the Inter-Quartile Range (IQR) method.

    For every column in *columns*, values below ``Q1 - 1.5 * IQR`` are
    clipped up to that lower bound, and values above ``Q3 + 1.5 * IQR``
    are clipped down to that upper bound.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe (a copy is made internally).
    columns : list[str]
        Column names on which to detect and cap outliers.

    Returns
    -------
    pd.DataFrame
        Dataframe with outliers capped.
    """
    df = df.copy()

    for col in columns:
        if col not in df.columns:
            logger.warning("Column '%s' not found — skipping outlier capping.", col)
            continue

        q1: float = float(df[col].quantile(0.25))
        q3: float = float(df[col].quantile(0.75))
        iqr: float = q3 - q1
        lower_bound: float = q1 - 1.5 * iqr
        upper_bound: float = q3 + 1.5 * iqr

        n_low: int = int((df[col] < lower_bound).sum())
        n_high: int = int((df[col] > upper_bound).sum())

        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

        if n_low + n_high > 0:
            logger.info(
                "Outliers in '%s': %d below (%.2f), %d above (%.2f) — capped.",
                col,
                n_low,
                lower_bound,
                n_high,
                upper_bound,
            )

    return df


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Exploratory Data Analysis (EDA) — Visualisations
# ──────────────────────────────────────────────────────────────────────────────


def perform_eda(df: pd.DataFrame, disease: str) -> None:
    """Generate and save EDA plots for the given disease dataset.

    Four figures are saved to the ``images/`` directory:

    1. **Correlation heatmap** — annotated Seaborn heatmap.
    2. **Feature histograms** — subplot grid of distributions.
    3. **Class distribution** — bar chart of target-class counts.
    4. **Box plots** — side-by-side box plots for every feature.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe (after missing-value and outlier handling).
    disease : str
        ``'diabetes'`` or ``'heart'``.
    """
    ensure_dirs()
    config = get_disease_config(disease)
    disease_lower: str = disease.strip().lower()
    display_name: str = str(config["display_name"])
    target_col: str = str(config["target"])
    features: List[str] = list(config["features"])  # type: ignore[arg-type]

    # Pick a style that is available in the installed Matplotlib version.
    try:
        plt.style.use("seaborn-v0_8-darkgrid")
    except OSError:
        try:
            plt.style.use("seaborn-darkgrid")
        except OSError:
            plt.style.use("ggplot")

    # ── 1. Correlation heatmap ──────────────────────────────────────────
    logger.info("Generating correlation heatmap for %s …", display_name)
    fig, ax = plt.subplots(figsize=(12, 10))
    corr_matrix = df.corr(numeric_only=True)
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(f"{display_name} — Feature Correlation Heatmap", fontsize=14)
    plt.tight_layout()
    heatmap_path = IMAGES_DIR / f"{disease_lower}_correlation_heatmap.png"
    fig.savefig(heatmap_path, dpi=150)
    plt.close(fig)
    logger.info("Saved: %s", heatmap_path)

    # ── 2. Feature histograms ──────────────────────────────────────────
    logger.info("Generating feature histograms for %s …", display_name)
    n_features: int = len(features)
    n_cols_grid: int = 3
    n_rows_grid: int = (n_features + n_cols_grid - 1) // n_cols_grid

    fig, axes = plt.subplots(
        n_rows_grid, n_cols_grid, figsize=(5 * n_cols_grid, 4 * n_rows_grid)
    )
    axes_flat = axes.flatten() if n_features > 1 else [axes]

    for idx, feat in enumerate(features):
        if feat in df.columns:
            axes_flat[idx].hist(
                df[feat].dropna(), bins=30, edgecolor="black", alpha=0.7
            )
            axes_flat[idx].set_title(feat, fontsize=11)
            axes_flat[idx].set_xlabel(feat)
            axes_flat[idx].set_ylabel("Frequency")

    # Hide unused subplots
    for idx in range(n_features, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle(f"{display_name} — Feature Distributions", fontsize=14, y=1.01)
    plt.tight_layout()
    hist_path = IMAGES_DIR / f"{disease_lower}_feature_histograms.png"
    fig.savefig(hist_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", hist_path)

    # ── 3. Class distribution bar chart ────────────────────────────────
    logger.info("Generating class distribution chart for %s …", display_name)
    fig, ax = plt.subplots(figsize=(6, 5))
    class_counts = df[target_col].value_counts().sort_index()
    class_counts.plot(kind="bar", color=["#3498db", "#e74c3c"], edgecolor="black", ax=ax)
    ax.set_title(f"{display_name} — Class Distribution", fontsize=14)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_xticklabels(
        [f"Class {int(c)}" for c in class_counts.index], rotation=0
    )
    for i, (cls, count) in enumerate(class_counts.items()):
        ax.text(i, count + 5, str(count), ha="center", fontsize=11)
    plt.tight_layout()
    dist_path = IMAGES_DIR / f"{disease_lower}_class_distribution.png"
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)
    logger.info("Saved: %s", dist_path)

    # ── 4. Box plots ───────────────────────────────────────────────────
    logger.info("Generating box plots for %s …", display_name)
    fig, axes = plt.subplots(
        n_rows_grid, n_cols_grid, figsize=(5 * n_cols_grid, 4 * n_rows_grid)
    )
    axes_flat = axes.flatten() if n_features > 1 else [axes]

    for idx, feat in enumerate(features):
        if feat in df.columns:
            axes_flat[idx].boxplot(df[feat].dropna(), vert=True)
            axes_flat[idx].set_title(feat, fontsize=11)
            axes_flat[idx].set_ylabel(feat)

    for idx in range(n_features, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle(f"{display_name} — Box Plots", fontsize=14, y=1.01)
    plt.tight_layout()
    box_path = IMAGES_DIR / f"{disease_lower}_boxplots.png"
    fig.savefig(box_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", box_path)

    logger.info("EDA complete for %s — all figures saved to %s/", display_name, IMAGES_DIR)


# ──────────────────────────────────────────────────────────────────────────────
# 5.  End-to-End Preprocessing Pipeline
# ──────────────────────────────────────────────────────────────────────────────


def preprocess_data(
    disease: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Run the full preprocessing pipeline for a disease dataset.

    Pipeline steps (in order):
        1. Load raw CSV.
        2. Handle missing / implausible values.
        3. Cap outliers (IQR method).
        4. Generate & save EDA figures.
        5. Split features / target.
        6. Train/test split (80/20, stratified).
        7. Fit ``StandardScaler`` on training data and transform both sets.
        8. Apply SMOTE oversampling **on the training set only**.
        9. Save the fitted scaler to ``models/{disease}_scaler.joblib``.

    Parameters
    ----------
    disease : str
        ``'diabetes'`` or ``'heart'``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]
        ``(X_train, X_test, y_train, y_test, scaler)``

    Raises
    ------
    FileNotFoundError
        If the dataset CSV is missing.
    ValueError
        If *disease* is not supported.
    Exception
        Any unexpected error is logged and re-raised.
    """
    ensure_dirs()
    config = get_disease_config(disease)
    disease_lower: str = disease.strip().lower()
    display_name: str = str(config["display_name"])
    features: List[str] = list(config["features"])  # type: ignore[arg-type]
    target_col: str = str(config["target"])

    logger.info("=" * 60)
    logger.info("Starting preprocessing pipeline for %s", display_name)
    logger.info("=" * 60)

    try:
        # 1. Load
        df: pd.DataFrame = load_dataset(disease_lower)

        # 2. Missing values
        df = handle_missing_values(df, disease_lower)

        # 3. Outliers
        df = detect_and_handle_outliers(df, features)

        # 4. EDA
        perform_eda(df, disease_lower)

        # 5. Feature / target split
        X: pd.DataFrame = df[features]
        y: pd.Series = df[target_col]
        logger.info("Features shape: %s | Target shape: %s", X.shape, y.shape)

        # 6. Train / test split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        logger.info(
            "Train/test split — train: %d, test: %d", len(X_train), len(X_test)
        )

        # 7. Feature scaling (fit on train only)
        scaler = StandardScaler()
        X_train_scaled: np.ndarray = scaler.fit_transform(X_train)
        X_test_scaled: np.ndarray = scaler.transform(X_test)
        logger.info("StandardScaler fitted on training data and applied.")

        # 8. SMOTE oversampling (training set only)
        smote = SMOTE(random_state=RANDOM_STATE)
        X_train_resampled, y_train_resampled = smote.fit_resample(
            X_train_scaled, y_train
        )
        logger.info(
            "SMOTE applied — training set: %d → %d samples",
            len(X_train_scaled),
            len(X_train_resampled),
        )

        # 9. Save scaler
        scaler_path = MODELS_DIR / f"{disease_lower}_scaler.joblib"
        joblib.dump(scaler, scaler_path)
        logger.info("Scaler saved to %s", scaler_path)

        # Convert y arrays to numpy for consistency
        y_train_arr: np.ndarray = np.asarray(y_train_resampled)
        y_test_arr: np.ndarray = np.asarray(y_test)

        logger.info(
            "Preprocessing complete for %s. "
            "X_train: %s, X_test: %s, y_train: %s, y_test: %s",
            display_name,
            X_train_resampled.shape,
            X_test_scaled.shape,
            y_train_arr.shape,
            y_test_arr.shape,
        )
        logger.info("=" * 60)

        return X_train_resampled, X_test_scaled, y_train_arr, y_test_arr, scaler

    except Exception:
        logger.exception(
            "Preprocessing pipeline failed for %s.", display_name
        )
        raise
