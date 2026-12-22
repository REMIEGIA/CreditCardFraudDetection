"""Shared data loading, preprocessing, evaluation, and plotting utilities.

These helpers centralize common pipeline steps used by ``src/run_all.py`` and
all ten individual modules in ``algorithms/`` so there is no drift between
standalone runs and full benchmark runs.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
TARGET = "Class"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def setup_logging(out_dir: Path, log_filename: str = "run_log.txt") -> None:
    """Configure console and file logging inside ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(out_dir / log_filename, mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def load_and_validate(path: Path) -> pd.DataFrame:
    """Load ``creditcard.csv`` and validate schema, values, and target labels."""
    logging.info("Reading dataset: %s", path)
    df = pd.read_csv(path)
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[required].copy()
    if df.isna().any().any():
        raise ValueError("Dataset contains missing values. Handle them explicitly before modeling.")
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains infinite or non-finite values.")
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Class must contain only 0 and 1.")
    if (df["Amount"] < 0).any():
        raise ValueError("Amount contains negative values; log1p transform is not valid.")

    df[TARGET] = df[TARGET].astype(int)
    logging.info("Shape=%s | class counts=%s", df.shape, df[TARGET].value_counts().to_dict())
    return df


def make_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Apply ``log1p(Amount)`` and fit ``StandardScaler`` on training rows only."""
    Xtr = train_df[FEATURES].copy()
    Xte = test_df[FEATURES].copy()
    Xtr["Amount"] = np.log1p(Xtr["Amount"])
    Xte["Amount"] = np.log1p(Xte["Amount"])

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)
    return Xtr_s.astype(np.float32), Xte_s.astype(np.float32), scaler


def split_and_preprocess(data_path: Path, test_size: float = 0.20, seed: int = SEED):
    """Load dataset, perform stratified train/test split, and preprocess features."""
    df = load_and_validate(data_path)
    y = df[TARGET].to_numpy()
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=test_size, random_state=seed, stratify=y
    )
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    ytr, yte = y[train_idx], y[test_idx]
    Xtr, Xte, scaler = make_features(train_df, test_df)
    logging.info(
        "Train=%d Test=%d | train fraud=%d test fraud=%d",
        len(ytr), len(yte), int(ytr.sum()), int(yte.sum()),
    )
    return Xtr, Xte, ytr, yte, scaler


def prepare_normal_training_data(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    max_normal: int = 50000,
    seed: int = SEED,
):
    """Select legitimate (``Class == 0``) training rows, capped at ``max_normal``."""
    normal = Xtr[ytr == 0]
    rng = np.random.default_rng(seed)
    if len(normal) > max_normal:
        normal = normal[rng.choice(len(normal), max_normal, replace=False)]
    prevalence = float(ytr.mean())
    logging.info(
        "Unsupervised normal training rows=%d; train fraud prevalence=%.6f",
        len(normal), prevalence,
    )
    return normal, prevalence, rng


def sample_rows(X: np.ndarray, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    """Return a uniform random subset without replacement if ``len(X) > max_rows``."""
    n = min(max_rows, len(X))
    if len(X) <= n:
        return X
    return X[rng.choice(len(X), n, replace=False)]


def prepare_supervised_training_data(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    max_train: int = 200000,
    seed: int = SEED,
):
    """Keep all fraud cases and subsample negatives if training rows exceed ``max_train``."""
    rng = np.random.default_rng(seed)
    if len(ytr) > max_train:
        pos_idx = np.flatnonzero(ytr == 1)
        neg_idx = np.flatnonzero(ytr == 0)
        keep_neg = min(len(neg_idx), max(1, max_train - len(pos_idx)))
        chosen = np.concatenate([pos_idx, rng.choice(neg_idx, keep_neg, replace=False)])
        chosen.sort()
        Xfit, yfit = Xtr[chosen], ytr[chosen]
    else:
        Xfit, yfit = Xtr, ytr
    pos_weight = max(1.0, float((yfit == 0).sum() / max((yfit == 1).sum(), 1)))
    return Xfit, yfit, pos_weight


def safe_auc(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Compute PR-AUC (average precision) and ROC-AUC safely."""
    try:
        return float(average_precision_score(y, scores)), float(roc_auc_score(y, scores))
    except Exception:
        return float("nan"), float("nan")


def metrics_at_threshold(
    name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    elapsed: float,
    kind: str,
) -> tuple[dict, np.ndarray]:
    """Compute classification, ranking, and confusion-matrix metrics at ``threshold``."""
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    ap, roc = safe_auc(y_true, scores)
    row = {
        "algorithm": name,
        "type": kind,
        "status": "OK",
        "average_precision_PR_AUC": ap,
        "roc_auc": roc,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "alerts": int(pred.sum()),
        "test_rows": int(len(y_true)),
        "seconds": float(elapsed),
    }
    return row, pred


def save_prediction(
    out_dir: Path,
    name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    pred: np.ndarray,
    kind: str,
) -> None:
    """Write per-transaction test predictions to ``predictions_<name>.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "y_true": y_true,
        "anomaly_or_fraud_score": scores,
        "predicted_fraud": pred,
        "model_type": kind,
    }).to_csv(out_dir / f"predictions_{name}.csv", index=False)


def evaluate_and_record(
    name: str,
    yte: np.ndarray,
    score_test: np.ndarray,
    threshold: float,
    start_time: float,
    kind: str,
    out_dir: Path,
):
    """Evaluate scores at ``threshold``, persist CSV predictions, and build curve data."""
    elapsed = time.perf_counter() - start_time
    row, pred = metrics_at_threshold(name, yte, score_test, threshold, elapsed, kind)
    save_prediction(out_dir, name, yte, score_test, pred, kind)
    precision_pts, recall_pts, _ = precision_recall_curve(yte, score_test)
    fpr, tpr, _ = roc_curve(yte, score_test)
    curve = (name, precision_pts, recall_pts, fpr, tpr)
    logging.info(
        "%s | PR-AUC=%.5f ROC-AUC=%.5f P=%.4f R=%.4f F1=%.4f",
        name, row["average_precision_PR_AUC"], row["roc_auc"],
        row["precision"], row["recall"], row["f1"],
    )
    return row, curve


def evaluate_unsupervised(
    name: str,
    yte: np.ndarray,
    score_train: np.ndarray,
    score_test: np.ndarray,
    prevalence: float,
    start_time: float,
    out_dir: Path,
):
    """Calibrate threshold from training-normal quantile matching training fraud prevalence."""
    # Alert-rate calibration uses training prevalence, not test labels.
    threshold = float(np.quantile(score_train, 1.0 - prevalence))
    return evaluate_and_record(name, yte, score_test, threshold, start_time, "unsupervised", out_dir)


def evaluate_supervised(
    name: str,
    yte: np.ndarray,
    scores: np.ndarray,
    start_time: float,
    out_dir: Path,
    threshold: float = 0.5,
):
    """Evaluate supervised probability scores at the fixed benchmark threshold (0.5)."""
    return evaluate_and_record(name, yte, scores, threshold, start_time, "supervised", out_dir)


def score_supervised_model(model, Xte: np.ndarray) -> np.ndarray:
    """Return predicted fraud probabilities or min-max normalized decision scores."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(Xte)[:, 1]
    raw = model.decision_function(Xte)
    return (raw - raw.min()) / (raw.max() - raw.min() + 1e-12)


def plot_curves(curves: list, out_dir: Path) -> None:
    """Save combined Precision-Recall and ROC curve figures."""
    if not curves:
        return
    fig, ax = plt.subplots(figsize=(10, 7))
    for name, p, r, _, _ in curves:
        ax.plot(r, p, label=name)
    ax.set(title="Precision–Recall Curves", xlabel="Recall", ylabel="Precision")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "precision_recall_curves.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    for name, _, _, fpr, tpr in curves:
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.set(title="ROC Curves", xlabel="False Positive Rate", ylabel="True Positive Rate")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curves.png", dpi=180)
    plt.close(fig)


def plot_confusion_matrices(result_rows: list[dict], out_dir: Path) -> None:
    """Save a grid of confusion matrices for all completed algorithms."""
    completed = [r for r in result_rows if r.get("status") == "OK"]
    if not completed:
        return
    n = len(completed)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 4 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, item in zip(axes, completed):
        cm = np.array([[item["tn"], item["fp"]], [item["fn"], item["tp"]]])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(item["algorithm"].replace("_", " "))
        ax.set_xticks([0, 1], labels=["Predicted 0", "Predicted 1"])
        ax.set_yticks([0, 1], labels=["Actual 0", "Actual 1"])
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, f"{value:,}", ha="center", va="center")
    for ax in axes[len(completed):]:
        ax.axis("off")
    fig.suptitle("Confusion Matrices at Reported Operating Thresholds")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png", dpi=180)
    plt.close(fig)


def run_standalone_cli(
    algorithm_name: str,
    model_type: str,
    run_fn: Callable,
    description: str,
) -> None:
    """Provide a uniform CLI wrapper for running a single algorithm module."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", required=True, help="Path to creditcard.csv")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--test-size", type=float, default=0.20)
    if model_type == "unsupervised":
        parser.add_argument("--max-normal-train", type=int, default=50000)
        parser.add_argument("--max-lof-train", type=int, default=20000)
        parser.add_argument("--max-svm-train", type=int, default=10000)
    else:
        parser.add_argument("--max-supervised-train", type=int, default=200000)
    args = parser.parse_args()

    out_dir = Path(args.output)
    setup_logging(out_dir, log_filename=f"run_log_{algorithm_name}.txt")
    Xtr, Xte, ytr, yte, _ = split_and_preprocess(Path(args.data), test_size=args.test_size)

    if model_type == "unsupervised":
        normal, prevalence, rng = prepare_normal_training_data(
            Xtr, ytr, max_normal=args.max_normal_train
        )
        kwargs = {
            "normal_train": normal,
            "Xte": Xte,
            "yte": yte,
            "prevalence": prevalence,
            "out_dir": out_dir,
            "rng": rng,
        }
        if algorithm_name == "local_outlier_factor":
            kwargs["max_samples"] = args.max_lof_train
        elif algorithm_name == "one_class_svm":
            kwargs["max_samples"] = args.max_svm_train
        elif algorithm_name == "gaussian_mixture_model":
            kwargs["max_samples"] = args.max_normal_train
        result = run_fn(**kwargs)
    else:
        Xfit, yfit, pos_weight = prepare_supervised_training_data(
            Xtr, ytr, max_train=args.max_supervised_train
        )
        result = run_fn(
            Xfit=Xfit,
            yfit=yfit,
            Xte=Xte,
            yte=yte,
            out_dir=out_dir,
            pos_weight=pos_weight,
        )

    if result is not None:
        row, _ = result
        logging.info("Standalone %s completed in %.3fs", algorithm_name, row["seconds"])
