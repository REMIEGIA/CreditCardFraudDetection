"""05 - Gaussian Mixture Model (Unsupervised Probabilistic Density Detection).

Models legitimate transactions as a mixture of 5 Gaussian components with
diagonal covariance matrices for numerical stability across the 30 standardized
features. Anomaly score equals the negated per-sample log-likelihood.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.utils import SEED, evaluate_unsupervised, run_standalone_cli, sample_rows

ALGORITHM_NAME = "gaussian_mixture_model"
MODEL_TYPE = "unsupervised"


def build_model(seed: int = SEED) -> GaussianMixture:
    """Initialize 5-component diagonal-covariance Gaussian Mixture Model."""
    return GaussianMixture(
        n_components=5,
        covariance_type="diag",
        reg_covar=1e-5,
        random_state=seed,
        max_iter=200,
    )


def run(
    normal_train: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    prevalence: float,
    out_dir: Path,
    max_samples: int = 50000,
    rng: np.random.Generator | None = None,
    seed: int = SEED,
):
    """Fit GMM on normal rows, score test rows via negative log-likelihood, and evaluate."""
    try:
        start = time.perf_counter()
        if rng is None:
            rng = np.random.default_rng(seed)

        # Ensure training rows do not exceed max_samples (matches benchmark sampling behavior).
        gmm_train = sample_rows(normal_train, max_samples, rng)

        # Fit density estimator exclusively on legitimate scaled transactions.
        model = build_model(seed=seed)
        model.fit(gmm_train)

        # Negate log-likelihood so lower probability density yields a higher anomaly score.
        score_train = -model.score_samples(gmm_train)
        score_test = -model.score_samples(Xte)

        # Calibrate alert threshold from training-normal score distribution, not test labels.
        return evaluate_unsupervised(
            ALGORITHM_NAME, yte, score_train, score_test, prevalence, start, out_dir
        )
    except Exception as e:
        logging.exception("GMM failed: %s", e)
        return None


if __name__ == "__main__":
    run_standalone_cli(
        algorithm_name=ALGORITHM_NAME,
        model_type=MODEL_TYPE,
        run_fn=run,
        description="Run Gaussian Mixture Model credit-card fraud anomaly detector.",
    )
