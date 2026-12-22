"""03 - One-Class SVM (Unsupervised Boundary-Based Anomaly Detection).

Learns a smooth RBF-kernel decision boundary enclosing legitimate training
transactions. Because RBF SVM fitting scales quadratically to cubically with
sample size, the training subset is explicitly capped (default 10,000 rows).
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.svm import OneClassSVM

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.utils import SEED, evaluate_unsupervised, run_standalone_cli, sample_rows

ALGORITHM_NAME = "one_class_svm"
MODEL_TYPE = "unsupervised"


def build_model(prevalence: float) -> OneClassSVM:
    """Initialize RBF One-Class SVM with ``nu`` anchored to training fraud prevalence."""
    return OneClassSVM(
        kernel="rbf",
        gamma="scale",
        nu=max(prevalence, 0.001),
        cache_size=2000,
    )


def run(
    normal_train: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    prevalence: float,
    out_dir: Path,
    max_samples: int = 10000,
    rng: np.random.Generator | None = None,
    seed: int = SEED,
):
    """Subsample normal rows, fit One-Class SVM, score held-out rows, and evaluate."""
    try:
        start = time.perf_counter()
        if rng is None:
            rng = np.random.default_rng(seed)

        # Deliberately smaller fit sample due to high computational cost of RBF kernel SVM.
        svm_train = sample_rows(normal_train, max_samples, rng)

        # Train boundary model exclusively on legitimate scaled transactions.
        model = build_model(prevalence)
        model.fit(svm_train)

        # Negate signed distance to separating boundary so higher scores mean more anomalous.
        score_train = -model.decision_function(svm_train).ravel()
        score_test = -model.decision_function(Xte).ravel()

        # Threshold is taken from the (1 - training prevalence) quantile of training-normal scores.
        return evaluate_unsupervised(
            ALGORITHM_NAME, yte, score_train, score_test, prevalence, start, out_dir
        )
    except Exception as e:
        logging.exception("One-Class SVM failed: %s", e)
        return None


if __name__ == "__main__":
    run_standalone_cli(
        algorithm_name=ALGORITHM_NAME,
        model_type=MODEL_TYPE,
        run_fn=run,
        description="Run One-Class SVM credit-card fraud anomaly detector.",
    )
