"""07 - XGBoost (Supervised Regularized Gradient Boosted Trees).

Trains a depth-wise gradient boosted tree ensemble with row/column subsampling,
L2 regularization, ``scale_pos_weight`` derived from the training class ratio,
and ``eval_metric="aucpr"`` suited for imbalanced binary classification.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.utils import (
    SEED,
    evaluate_supervised,
    run_standalone_cli,
    score_supervised_model,
)

ALGORITHM_NAME = "xgboost"
MODEL_TYPE = "supervised"


def build_model(pos_weight: float, seed: int = SEED):
    """Initialize XGBoost with class-imbalance scaling and L2 regularization."""
    return XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=pos_weight,
        eval_metric="aucpr",
        random_state=seed,
        n_jobs=-1,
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
    """Fit XGBoost on labeled training rows, predict fraud probabilities, and evaluate."""
    if XGBClassifier is None:
        logging.warning("XGBoost SKIPPED: package not installed.")
        return None

    try:
        start = time.perf_counter()

        # Compute negative-to-positive ratio from training labels if not supplied by runner.
        if pos_weight is None:
            pos_weight = max(1.0, float((yfit == 0).sum() / max((yfit == 1).sum(), 1)))

        # Fit regularized depth-wise boosted trees on preprocessed training data.
        model = build_model(pos_weight=pos_weight, seed=seed)
        model.fit(Xfit, yfit)

        # Predict fraud probabilities on the held-out test split.
        scores = score_supervised_model(model, Xte)

        # Evaluate at the fixed benchmark threshold (0.5).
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
        description="Run XGBoost supervised credit-card fraud classifier.",
    )
