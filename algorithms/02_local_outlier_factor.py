"""02 - Local Outlier Factor (Unsupervised Novelty Detection).

Uses scikit-learn's LocalOutlierFactor in novelty mode (``novelty=True``) so a
model fitted only on legitimate training transactions can score unseen held-out
test transactions by local density deviation relative to their 35 nearest neighbors.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.utils import SEED, evaluate_unsupervised, run_standalone_cli, sample_rows

ALGORITHM_NAME = "local_outlier_factor"
MODEL_TYPE = "unsupervised"


def build_model() -> LocalOutlierFactor:
    """Initialize Local Outlier Factor in novelty-detection mode."""
    return LocalOutlierFactor(
        n_neighbors=35,
        novelty=True,
        contamination="auto",
        n_jobs=-1,
    )


def run(
    normal_train: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    prevalence: float,
    out_dir: Path,
    max_samples: int = 20000,
    rng: np.random.Generator | None = None,
    seed: int = SEED,
):
    """Subsample normal rows if needed, fit LOF (novelty mode), score, and evaluate."""
    try:
        start = time.perf_counter()
        if rng is None:
            rng = np.random.default_rng(seed)

        # Cap fit sample size because k-NN distance queries scale poorly on very large sets.
        lof_train = sample_rows(normal_train, max_samples, rng)

        # Fit density estimator only on legitimate training transactions.
        model = build_model()
        model.fit(lof_train)

        # Negate score_samples so larger values correspond to lower local density (more anomalous).
        score_train = -model.score_samples(lof_train)
        score_test = -model.score_samples(Xte)

        # Calibrate alert threshold from training-normal score distribution, not test labels.
        return evaluate_unsupervised(
            ALGORITHM_NAME, yte, score_train, score_test, prevalence, start, out_dir
        )
    except Exception as e:
        logging.exception("LOF failed: %s", e)
        return None


if __name__ == "__main__":
    run_standalone_cli(
        algorithm_name=ALGORITHM_NAME,
        model_type=MODEL_TYPE,
        run_fn=run,
        description="Run Local Outlier Factor (novelty mode) credit-card fraud detector.",
    )
