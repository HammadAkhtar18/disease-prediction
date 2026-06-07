"""
Prediction module for the Disease Prediction System.

Handles model loading, inference, probability estimation, risk
categorisation, and SHAP-based explainability for trained disease
prediction models.

Usage
-----
>>> from src.predict import predict, get_shap_explanation
>>> result = predict("diabetes", {"Glucose": 150, "BMI": 33.6, ...})
>>> print(result["risk_category"])
'High Risk'
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.utils import get_disease_config

# ---------------------------------------------------------------------------
# Module-level constants & logger
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# Project root is two levels up from this file (src/predict.py → project root)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODELS_DIR = _PROJECT_ROOT / "models"


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(disease: str) -> Tuple[Any, StandardScaler]:
    """Load the best trained model and its associated scaler for *disease*.

    Parameters
    ----------
    disease : str
        Disease key (e.g. ``"diabetes"`` or ``"heart"``).

    Returns
    -------
    model : sklearn estimator
        The trained classifier loaded from
        ``models/{disease}_best_model.joblib``.
    scaler : StandardScaler
        The fitted scaler loaded from
        ``models/{disease}_scaler.joblib``.

    Raises
    ------
    FileNotFoundError
        If either the model or scaler file is missing on disk.
    RuntimeError
        If the files exist but cannot be deserialised.
    """
    disease_key = disease.lower().strip()

    model_path = _MODELS_DIR / f"{disease_key}_best_model.joblib"
    scaler_path = _MODELS_DIR / f"{disease_key}_scaler.joblib"

    # --- validate paths -------------------------------------------------------
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            f"Please train the {disease} model first by running the training pipeline."
        )
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Scaler file not found: {scaler_path}\n"
            f"Please train the {disease} model first by running the training pipeline."
        )

    # --- load -----------------------------------------------------------------
    try:
        model = joblib.load(model_path)
        logger.info("Loaded model from %s", model_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load model from {model_path}: {exc}"
        ) from exc

    try:
        scaler = joblib.load(scaler_path)
        logger.info("Loaded scaler from %s", scaler_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load scaler from {scaler_path}: {exc}"
        ) from exc

    return model, scaler


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def _classify_risk(probability: float) -> str:
    """Map a positive-class probability to a human-readable risk category.

    Parameters
    ----------
    probability : float
        Predicted probability for the positive class (0.0 – 1.0).

    Returns
    -------
    str
        ``'Low Risk'``, ``'Medium Risk'``, or ``'High Risk'``.
    """
    if probability < 0.3:
        return "Low Risk"
    elif probability < 0.7:
        return "Medium Risk"
    else:
        return "High Risk"


def predict(disease: str, input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Run end-to-end prediction for a single patient record.

    Parameters
    ----------
    disease : str
        Disease key (``"diabetes"`` or ``"heart"``).
    input_data : dict
        Mapping of feature names → numeric values.  All features required by
        the disease config must be present.

    Returns
    -------
    dict
        ``prediction``      – binary label (0 or 1)
        ``probability``     – float probability of the positive class
        ``risk_category``   – ``'Low Risk'`` / ``'Medium Risk'`` / ``'High Risk'``
        ``prediction_label`` – ``'Positive'`` or ``'Negative'``

    Raises
    ------
    FileNotFoundError
        If trained model/scaler files are missing.
    ValueError
        If required features are missing from *input_data*.
    """
    # 1. Load model & scaler ---------------------------------------------------
    model, scaler = load_model(disease)

    # 2. Build feature DataFrame -----------------------------------------------
    config = get_disease_config(disease)
    features: List[str] = config["features"]

    missing = [f for f in features if f not in input_data]
    if missing:
        raise ValueError(
            f"Missing features for {disease} prediction: {missing}"
        )

    df = pd.DataFrame([{feat: input_data[feat] for feat in features}])

    # 3. Scale -----------------------------------------------------------------
    df_scaled = pd.DataFrame(
        scaler.transform(df),
        columns=features,
    )

    # 4. Predict ---------------------------------------------------------------
    prediction: int = int(model.predict(df_scaled)[0])

    # Probability — handle models that don't support predict_proba
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(df_scaled)[0]
        probability: float = float(probabilities[1])  # P(positive class)
    elif hasattr(model, "decision_function"):
        # Sigmoid approximation for SVM-like models
        decision = model.decision_function(df_scaled)[0]
        probability = float(1.0 / (1.0 + np.exp(-decision)))
    else:
        probability = float(prediction)  # fallback: 0.0 or 1.0

    # 5. Classify risk ---------------------------------------------------------
    risk_category = _classify_risk(probability)
    prediction_label = "Positive" if prediction == 1 else "Negative"

    result: Dict[str, Any] = {
        "prediction": prediction,
        "probability": round(probability, 4),
        "risk_category": risk_category,
        "prediction_label": prediction_label,
    }

    logger.info(
        "Prediction for %s: label=%s  prob=%.4f  risk=%s",
        disease,
        prediction_label,
        probability,
        risk_category,
    )
    return result


# ---------------------------------------------------------------------------
# SHAP Explainability
# ---------------------------------------------------------------------------

def get_shap_explanation(
    disease: str,
    input_data: Dict[str, Any],
) -> Tuple[np.ndarray, float, List[str]]:
    """Compute SHAP values for a single patient record.

    Uses the most appropriate SHAP explainer for the underlying model type:

    * **TreeExplainer** – for tree-based models (Random Forest, XGBoost, …)
    * **LinearExplainer** – for linear models (Logistic Regression, SVM, …)
    * **KernelExplainer** – universal fallback (slower)

    Parameters
    ----------
    disease : str
        Disease key.
    input_data : dict
        Feature name → value mapping for a single patient.

    Returns
    -------
    shap_values : np.ndarray
        SHAP values array for the input sample.  For binary classifiers the
        shape is ``(1, n_features)`` (positive-class contribution).
    expected_value : float
        Base (expected) value of the model output.
    feature_names : list[str]
        Ordered list of feature names matching the SHAP columns.

    Raises
    ------
    RuntimeError
        If SHAP computation fails for any reason.
    """
    try:
        import shap  # noqa: F811 – imported here to keep it optional
    except ImportError as exc:
        raise RuntimeError(
            "The `shap` package is required for explanations. "
            "Install it with: pip install shap"
        ) from exc

    # 1. Load model & scaler ---------------------------------------------------
    model, scaler = load_model(disease)
    config = get_disease_config(disease)
    feature_names: List[str] = config["features"]

    # 2. Prepare input ---------------------------------------------------------
    df = pd.DataFrame([{f: input_data[f] for f in feature_names}])
    df_scaled = pd.DataFrame(
        scaler.transform(df),
        columns=feature_names,
    )

    # 3. Choose explainer ------------------------------------------------------
    try:
        model_type = type(model).__name__.lower()
        logger.info("Selecting SHAP explainer for model type: %s", model_type)

        tree_keywords = {"randomforest", "gradient", "xgb", "lgb", "decision", "tree", "extra"}
        linear_keywords = {"logistic", "linear", "sgd", "ridge", "svm", "svc"}

        if any(kw in model_type for kw in tree_keywords):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(df_scaled)
            expected_value = explainer.expected_value

            # For binary classifiers, TreeExplainer may return a list
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # positive class
            if isinstance(expected_value, (list, np.ndarray)):
                expected_value = expected_value[1]

        elif any(kw in model_type for kw in linear_keywords):
            explainer = shap.LinearExplainer(model, df_scaled)
            shap_values = explainer.shap_values(df_scaled)
            expected_value = explainer.expected_value

            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            if isinstance(expected_value, (list, np.ndarray)):
                expected_value = float(expected_value[1]) if len(expected_value) > 1 else float(expected_value[0])

        else:
            # Universal fallback – KernelExplainer
            logger.info("Using KernelExplainer (fallback) for %s", model_type)

            def _predict_fn(x: np.ndarray) -> np.ndarray:
                """Wrapper returning positive-class probability."""
                if hasattr(model, "predict_proba"):
                    return model.predict_proba(x)[:, 1]
                return model.predict(x).astype(float)

            explainer = shap.KernelExplainer(_predict_fn, df_scaled)
            shap_values = explainer.shap_values(df_scaled, nsamples=100)
            expected_value = explainer.expected_value

        # Ensure numpy array and handle output formatting rules
        if isinstance(shap_values, list):
            shap_values = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0], dtype=float)
        else:
            shap_values = np.asarray(shap_values, dtype=float)

        # Extract positive class SHAP values for binary classifiers if shape is (n_samples, n_features, n_classes)
        if shap_values.ndim == 3 and shap_values.shape[-1] == 2:
            shap_values = shap_values[..., 1]

        shap_values = np.atleast_2d(shap_values)

        # Handle expected value formats
        expected_value_arr = np.asarray(expected_value)
        if expected_value_arr.ndim == 1 and expected_value_arr.shape[0] == 2:
            expected_value = float(expected_value_arr[1])
        else:
            expected_value = float(expected_value_arr.flat[0])

        logger.info(
            "SHAP explanation computed — %d features, expected_value=%.4f",
            shap_values.shape[-1],
            expected_value,
        )
        return shap_values, expected_value, feature_names

    except Exception as exc:
        raise RuntimeError(
            f"SHAP explanation failed for {disease}: {exc}"
        ) from exc
