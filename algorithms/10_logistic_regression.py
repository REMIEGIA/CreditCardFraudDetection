"""10 - Logistic Regression (Supervised Linear Baseline Classifier).

Serves as a fast, interpretable linear baseline trained with the LBFGS solver
and ``class_weight="balanced"`` on standardized features. Because of balanced
weighting, the default 0.5 probability threshold heavily favors recall over
precision on severely imbalanced datasets.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.utils import (
    SEED,
    evaluate_supervised,
    run_standalone_cli,
    score_supervised_model,
)

ALGORITHM_NAME = "logistic_regression"
MODEL_TYPE = "supervised"


def build_model(seed: int = SEED) -> LogisticRegression:
    """Initialize balanced Logistic Regression using the LBFGS optimizer."""
    return LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=seed,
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
    """Fit Logistic Regression on standardized features, predict probabilities, and evaluate."""
    try:
        start = time.perf_counter()

        # Fit linear log-odds boundary using class_weight="balanced" on scaled inputs.
        model = build_model(seed=seed)
        model.fit(Xfit, yfit)

        # Compute predicted probability of fraud (Class=1) on the held-out test set.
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
        description="Run Logistic Regression supervised credit-card fraud baseline.",
    )
