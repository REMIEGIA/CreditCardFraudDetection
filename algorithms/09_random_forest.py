"""09 - Random Forest (Supervised Bagged Decision Tree Ensemble).

Trains 400 randomized decision trees with ``min_samples_leaf=2`` and
``class_weight="balanced_subsample"`` so each bootstrap sample adjusts class
weights according to its own legitimate/fraud ratio.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.utils import (
    SEED,
    evaluate_supervised,
    run_standalone_cli,
    score_supervised_model,
)

ALGORITHM_NAME = "random_forest"
MODEL_TYPE = "supervised"


def build_model(seed: int = SEED) -> RandomForestClassifier:
    """Initialize Random Forest with per-bootstrap balanced class weighting."""
    return RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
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
    """Fit Random Forest on labeled training rows, predict fraud probabilities, and evaluate."""
    try:
        start = time.perf_counter()

        # Train bagged tree ensemble across all CPU cores using balanced bootstrap weights.
        model = build_model(seed=seed)
        model.fit(Xfit, yfit)

        # Average class-1 probabilities across the 400 trees.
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
        description="Run Random Forest supervised credit-card fraud classifier.",
    )
