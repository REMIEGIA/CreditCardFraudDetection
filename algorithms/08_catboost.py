"""08 - CatBoost (Supervised Oblivious-Tree Gradient Boosting).

Trains CatBoost using symmetric (oblivious) decision trees of depth 6 and
``auto_class_weights="Balanced"`` to counter extreme class imbalance.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.utils import (
    SEED,
    evaluate_supervised,
    run_standalone_cli,
    score_supervised_model,
)

ALGORITHM_NAME = "catboost"
MODEL_TYPE = "supervised"


def build_model(seed: int = SEED):
    """Initialize CatBoost with balanced automatic class weights."""
    return CatBoostClassifier(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        auto_class_weights="Balanced",
        verbose=False,
        random_seed=seed,
        thread_count=-1,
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
    """Fit CatBoost on labeled training rows, predict fraud probabilities, and evaluate."""
    if CatBoostClassifier is None:
        logging.warning("CatBoost SKIPPED: package not installed.")
        return None

    try:
        start = time.perf_counter()

        # Fit symmetric boosted trees with automatic balanced class weighting.
        model = build_model(seed=seed)
        model.fit(Xfit, yfit)

        # Predict probability of fraud (Class=1) for held-out transactions.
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
        description="Run CatBoost supervised credit-card fraud classifier.",
    )
