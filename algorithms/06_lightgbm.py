"""06 - LightGBM (Supervised Gradient Boosted Decision Trees).

Trains a leaf-wise gradient boosting classifier with balanced class weights
to handle severe class imbalance (~0.173% fraud). Outputs predicted fraud
probabilities evaluated at the fixed benchmark threshold of 0.5.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.utils import (
    SEED,
    evaluate_supervised,
    run_standalone_cli,
    score_supervised_model,
)

ALGORITHM_NAME = "lightgbm"
MODEL_TYPE = "supervised"


def build_model(seed: int = SEED):
    """Initialize LightGBM with balanced class weighting and benchmark hyperparameters."""
    return LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


def run(
    Xfit: np.ndarray,
    yfit: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    out_dir: Path,
    pos_weight: float | None = None,
    seed: int = SEED,
    threshold: float = 0.5,
):
    """Fit LightGBM on labeled training rows, predict fraud probabilities, and evaluate."""
    if LGBMClassifier is None:
        logging.warning("LightGBM SKIPPED: package not installed.")
        return None

    try:
        start = time.perf_counter()

        # Fit leaf-wise GBDT using balanced class weights on preprocessed features.
        model = build_model(seed=seed)
        model.fit(Xfit, yfit)

        # Predict probability of Class=1 (fraud) on the held-out test set.
        scores = score_supervised_model(model, Xte)

        # Evaluate at the standard benchmark operating threshold (0.5).
        return evaluate_supervised(
            ALGORITHM_NAME, yte, scores, start, out_dir, threshold=threshold
        )
    except Exception as e:
        logging.exception("%s failed: %s", ALGORITHM_NAME, e)
        return None


if __name__ == "__main__":
    run_standalone_cli(
        algorithm_name=ALGORITHM_NAME,
        model_type=MODEL_TYPE,
        run_fn=run,
        description="Run LightGBM supervised credit-card fraud classifier.",
    )
