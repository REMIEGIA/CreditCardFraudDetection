"""04 - Autoencoder (PyTorch Unsupervised Reconstruction-Based Detection).

Trains a symmetric fully-connected neural autoencoder (d -> 64 -> 16 -> 64 -> d)
on legitimate transactions only, minimizing mean squared reconstruction error.
Anomalous transactions are expected to produce higher MSE when reconstructed.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.utils import SEED, evaluate_unsupervised, run_standalone_cli

ALGORITHM_NAME = "autoencoder"
MODEL_TYPE = "unsupervised"


def build_model(input_dim: int):
    """Build the symmetric MLP autoencoder (input_dim -> 64 -> 16 -> 64 -> input_dim)."""

    class AE(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(d, 64),
                nn.ReLU(),
                nn.Linear(64, 16),
                nn.ReLU(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(16, 64),
                nn.ReLU(),
                nn.Linear(64, d),
            )

        def forward(self, x):
            return self.decoder(self.encoder(x))

    return AE(input_dim)


def compute_reconstruction_error(model, arr: np.ndarray, device, batch_size: int = 8192) -> np.ndarray:
    """Compute per-row MSE reconstruction error in memory-friendly batches."""
    parts = []
    with torch.no_grad():
        for i in range(0, len(arr), batch_size):
            batch = torch.tensor(arr[i : i + batch_size], dtype=torch.float32, device=device)
            mse = ((model(batch) - batch) ** 2).mean(dim=1).cpu().numpy()
            parts.append(mse)
    return np.concatenate(parts)


def run(
    normal_train: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    prevalence: float,
    out_dir: Path,
    rng: np.random.Generator | None = None,
    seed: int = SEED,
):
    """Train PyTorch Autoencoder on legitimate rows, score by MSE, and evaluate."""
    if torch is None or nn is None:
        logging.warning("Autoencoder SKIPPED: PyTorch is not installed.")
        return None

    try:
        start = time.perf_counter()
        torch.manual_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Prepare mini-batch loader containing only preprocessed legitimate transactions.
        x_train = torch.tensor(normal_train, dtype=torch.float32)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x_train),
            batch_size=1024,
            shuffle=True,
        )

        # Initialize network, Adam optimizer with L2 weight decay, and MSE loss.
        model = build_model(normal_train.shape[1]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        loss_fn = nn.MSELoss()

        # Train for 20 epochs to reconstruct normal transaction patterns.
        model.train()
        for _epoch in range(20):
            for (batch,) in loader:
                batch = batch.to(device)
                opt.zero_grad()
                loss = loss_fn(model(batch), batch)
                loss.backward()
                opt.step()

        # Score both training-normal and test transactions by mean squared reconstruction error.
        model.eval()
        score_train = compute_reconstruction_error(model, normal_train, device)
        score_test = compute_reconstruction_error(model, Xte, device)

        # Calibrate anomaly threshold from training-normal MSE quantile matching training prevalence.
        return evaluate_unsupervised(
            ALGORITHM_NAME, yte, score_train, score_test, prevalence, start, out_dir
        )
    except Exception as e:
        logging.exception("Autoencoder failed: %s", e)
        return None


if __name__ == "__main__":
    run_standalone_cli(
        algorithm_name=ALGORITHM_NAME,
        model_type=MODEL_TYPE,
        run_fn=run,
        description="Run PyTorch Autoencoder credit-card fraud anomaly detector.",
    )
