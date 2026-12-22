"""01 - Isolation Forest (Unsupervised Anomaly Detection).

Fits an ensemble of isolation trees exclusively on legitimate (Class=0)
training transactions. Higher negated decision scores indicate transactions
that are isolated in fewer random splits and are therefore more anomalous.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.utils import SEED, evaluate_unsupervised, run_standalone_cli

ALGORITHM_NAME = "isolation_forest"
MODEL_TYPE = "unsupervised"


def build_model(seed: int = SEED) -> IsolationForest:
    """Initialize Isolation Forest with the benchmark hyperparameters."""
    return IsolationForest(
        n_estimators=300,
        max_samples="auto",
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )


def run(
    normal_train: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    prevalence: float,
    out_dir: Path,
    rng: np.random.Generator | None = None,
    seed: int = SEED,
):
    """Train Isolation Forest on normal rows, score test rows, and evaluate."""
    try:
        start = time.perf_counter()

        # Fit strictly on preprocessed legitimate transactions (log1p Amount + StandardScaler).
        model = build_model(seed=seed)
        model.fit(normal_train)

        # Negate decision_function so higher values represent higher anomaly scores.
        score_train = -model.decision_function(normal_train)
        score_test = -model.decision_function(Xte)

        # Threshold is calibrated from training-normal scores at (1 - training fraud prevalence).
        return evaluate_unsupervised(
            ALGORITHM_NAME, yte, score_train, score_test, prevalence, start, out_dir
        )
    except Exception as e:
        logging.exception("Isolation Forest failed: %s", e)
        return None


if __name__ == "__main__":
    run_standalone_cli(
        algorithm_name=ALGORITHM_NAME,
        model_type=MODEL_TYPE,
        run_fn=run,
        description="Run Isolation Forest credit-card fraud anomaly detector.",
    )
