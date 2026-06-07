"""
Disease Prediction System Using Machine Learning
=================================================

Main entry point that orchestrates the full ML pipeline for disease prediction.

This script coordinates data preprocessing, model training, evaluation, and
report generation for multiple disease prediction tasks (Diabetes, Heart Disease).

Usage:
    python main.py                       # Train all diseases
    python main.py --disease diabetes    # Train diabetes only
    python main.py --disease heart       # Train heart disease only
    python main.py --skip-download       # Skip dataset download step

Author: Disease Prediction System Team
Date: 2026
"""

import argparse
import sys
import os
import logging
import time
from typing import List, Dict, Any

# Add project root to path for reliable imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import ensure_dirs, download_datasets, setup_logger, get_disease_config
from src.preprocessing import preprocess_data
from src.train import train_all_models
from src.evaluate import evaluate_all_models, generate_reports

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
SUPPORTED_DISEASES: List[str] = ["diabetes", "heart"]
VERSION: str = "1.0.0"

# ──────────────────────────────────────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────────────────────────────────────

def run_pipeline(diseases: List[str]) -> None:
    """Run the full ML pipeline for the specified diseases.

    For each disease the pipeline executes five stages:
        1. Data preprocessing (cleaning, splitting, scaling)
        2. Model training with hyperparameter tuning
        3. Model evaluation and metric computation
        4. Report and visualisation generation
        5. Logging of completion status

    Parameters
    ----------
    diseases : List[str]
        List of disease identifiers to process.  Each value must be one of
        the entries in ``SUPPORTED_DISEASES``.

    Raises
    ------
    ValueError
        If an unsupported disease identifier is provided.
    RuntimeError
        If any stage of the pipeline fails unexpectedly.
    """
    logger: logging.Logger = logging.getLogger(__name__)
    pipeline_results: Dict[str, Dict[str, Any]] = {}

    for disease in diseases:
        # ── Validate ──────────────────────────────────────────────────────
        if disease not in SUPPORTED_DISEASES:
            raise ValueError(
                f"Unsupported disease '{disease}'. "
                f"Choose from: {SUPPORTED_DISEASES}"
            )

        logger.info("=" * 70)
        logger.info(f"  Starting pipeline for: {disease.upper()}")
        logger.info("=" * 70)
        start_time: float = time.time()

        try:
            # ── Stage 1 — Preprocessing ──────────────────────────────────
            logger.info(f"[{disease}] Stage 1/4 — Preprocessing data …")
            X_train, X_test, y_train, y_test, scaler = preprocess_data(disease)
            logger.info(
                f"[{disease}] Preprocessing complete — "
                f"Train: {X_train.shape}, Test: {X_test.shape}"
            )

            # ── Stage 2 — Training ───────────────────────────────────────
            logger.info(f"[{disease}] Stage 2/4 — Training models …")
            models_data: Dict[str, Any] = train_all_models(
                disease, X_train, X_test, y_train, y_test
            )
            logger.info(
                f"[{disease}] Training complete — "
                f"{len(models_data)} model(s) trained"
            )

            # ── Stage 3 — Evaluation ─────────────────────────────────────
            logger.info(f"[{disease}] Stage 3/4 — Evaluating models …")
            all_metrics, best_model_name = evaluate_all_models(
                disease, models_data, X_test, y_test
            )
            logger.info(
                f"[{disease}] Evaluation complete — "
                f"Best model: {best_model_name}"
            )

            # ── Stage 4 — Reporting ──────────────────────────────────────
            logger.info(f"[{disease}] Stage 4/4 — Generating reports …")
            feature_names: List[str] = get_disease_config(disease)["features"]

            generate_reports(
                disease, all_metrics, best_model_name, feature_names
            )
            logger.info(f"[{disease}] Reports saved to reports/ directory")

            # ── Record results ───────────────────────────────────────────
            elapsed: float = time.time() - start_time
            pipeline_results[disease] = {
                "status": "SUCCESS",
                "best_model": best_model_name,
                "elapsed_seconds": round(elapsed, 2),
                "num_models": len(models_data),
            }
            logger.info(
                f"[{disease}] Pipeline completed in {elapsed:.2f}s"
            )

        except Exception as exc:
            elapsed = time.time() - start_time
            pipeline_results[disease] = {
                "status": "FAILED",
                "error": str(exc),
                "elapsed_seconds": round(elapsed, 2),
            }
            logger.error(
                f"[{disease}] Pipeline FAILED after {elapsed:.2f}s: {exc}",
                exc_info=True,
            )

    # ── Final summary ────────────────────────────────────────────────────────
    _print_summary(pipeline_results)


def _print_summary(results: Dict[str, Dict[str, Any]]) -> None:
    """Print a human-readable summary table of pipeline results.

    Parameters
    ----------
    results : Dict[str, Dict[str, Any]]
        Mapping of disease name → result metadata produced by ``run_pipeline``.
    """
    logger: logging.Logger = logging.getLogger(__name__)

    logger.info("\n" + "=" * 70)
    logger.info("  PIPELINE SUMMARY")
    logger.info("=" * 70)

    for disease, info in results.items():
        status: str = info["status"]
        elapsed: float = info["elapsed_seconds"]

        if status == "SUCCESS":
            best: str = info.get("best_model", "N/A")
            n_models: int = info.get("num_models", 0)
            logger.info(
                f"  ✓ {disease.upper():12s} | {status} | "
                f"Best: {best:25s} | Models: {n_models} | "
                f"Time: {elapsed:.2f}s"
            )
        else:
            error: str = info.get("error", "Unknown error")
            logger.info(
                f"  ✗ {disease.upper():12s} | {status} | "
                f"Error: {error[:50]} | Time: {elapsed:.2f}s"
            )

    logger.info("=" * 70)


# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Parse CLI arguments and launch the disease-prediction pipeline.

    Command-line arguments
    ----------------------
    --disease : str
        Which disease to train.  One of ``diabetes``, ``heart``, or ``all``
        (default: ``all``).
    --skip-download : flag
        When set, the dataset download step is skipped (useful when data
        files already exist locally).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Disease Prediction System — train and evaluate ML models "
            "for disease prediction."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py                     # Train all diseases\n"
            "  python main.py --disease diabetes   # Diabetes only\n"
            "  python main.py --skip-download      # Skip data download\n"
        ),
    )
    parser.add_argument(
        "--disease",
        type=str,
        choices=["diabetes", "heart", "all"],
        default="all",
        help="Disease to train models for (default: all)",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip the dataset download step",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}",
    )

    args = parser.parse_args()

    # ── Setup ─────────────────────────────────────────────────────────────
    logger: logging.Logger = setup_logger(__name__)
    logger.info(f"Disease Prediction System v{VERSION}")
    logger.info(f"Python {sys.version}")

    ensure_dirs()
    logger.info("Directory structure verified")

    # ── Dataset download ──────────────────────────────────────────────────
    if not args.skip_download:
        logger.info("Downloading datasets …")
        try:
            download_datasets()
            logger.info("Datasets ready")
        except Exception as exc:
            logger.warning(
                f"Dataset download failed: {exc}. "
                "Proceeding with existing local files (if any)."
            )
    else:
        logger.info("Skipping dataset download (--skip-download)")

    # ── Determine target diseases ─────────────────────────────────────────
    diseases: List[str] = (
        SUPPORTED_DISEASES if args.disease == "all" else [args.disease]
    )
    logger.info(f"Target diseases: {diseases}")

    # ── Execute pipeline ──────────────────────────────────────────────────
    run_pipeline(diseases)

    logger.info("All tasks finished. Exiting.")


if __name__ == "__main__":
    main()
