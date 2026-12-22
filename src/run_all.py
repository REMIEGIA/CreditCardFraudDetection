from __future__ import annotations

import argparse
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix, precision_recall_curve, roc_curve
)
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression

SEED = 42
TARGET = "Class"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def setup_logging(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(out_dir / "run_log.txt", mode="w", encoding="utf-8"),
            logging.StreamHandler()
        ],
        force=True
    )


def load_and_validate(path: Path) -> pd.DataFrame:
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
    """Fit amount transform and scaler on training data only."""
    Xtr = train_df[FEATURES].copy()
    Xte = test_df[FEATURES].copy()
    Xtr["Amount"] = np.log1p(Xtr["Amount"])
    Xte["Amount"] = np.log1p(Xte["Amount"])
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)
    return Xtr_s.astype(np.float32), Xte_s.astype(np.float32), scaler


def safe_auc(y, scores):
    try:
        return float(average_precision_score(y, scores)), float(roc_auc_score(y, scores))
    except Exception:
        return float("nan"), float("nan")


def metrics_at_threshold(name, y_true, scores, threshold, elapsed, kind):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    ap, roc = safe_auc(y_true, scores)
    return {
        "algorithm": name, "type": kind, "status": "OK",
        "average_precision_PR_AUC": ap, "roc_auc": roc,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold), "tn": int(tn), "fp": int(fp),
        "fn": int(fn), "tp": int(tp), "alerts": int(pred.sum()),
        "test_rows": int(len(y_true)), "seconds": float(elapsed)
    }, pred


def save_prediction(out_dir, name, y_true, scores, pred, kind):
    pd.DataFrame({
        "y_true": y_true, "anomaly_or_fraud_score": scores,
        "predicted_fraud": pred, "model_type": kind
    }).to_csv(out_dir / f"predictions_{name}.csv", index=False)


def fit_unsupervised_models(Xtr, Xte, ytr, yte, out_dir, max_normal, max_lof, max_svm):
    rows, curves = [], []
    normal = Xtr[ytr == 0]
    rng = np.random.default_rng(SEED)
    if len(normal) > max_normal:
        normal = normal[rng.choice(len(normal), max_normal, replace=False)]
    prevalence = float(ytr.mean())
    logging.info("Unsupervised normal training rows=%d; train fraud prevalence=%.6f", len(normal), prevalence)

    def evaluate(name, score_train, score_test, start):
        # Alert-rate calibration uses training prevalence, not test labels.
        threshold = float(np.quantile(score_train, 1.0 - prevalence))
        elapsed = time.perf_counter() - start
        row, pred = metrics_at_threshold(name, yte, score_test, threshold, elapsed, "unsupervised")
        rows.append(row)
        save_prediction(out_dir, name, yte, score_test, pred, "unsupervised")
        p, r, _ = precision_recall_curve(yte, score_test)
        fpr, tpr, _ = roc_curve(yte, score_test)
        curves.append((name, p, r, fpr, tpr))
        logging.info("%s | PR-AUC=%.5f ROC-AUC=%.5f P=%.4f R=%.4f F1=%.4f",
                     name, row["average_precision_PR_AUC"], row["roc_auc"],
                     row["precision"], row["recall"], row["f1"])

    # 1. Isolation Forest
    try:
        start = time.perf_counter()
        model = IsolationForest(n_estimators=300, max_samples="auto",
                                contamination="auto", random_state=SEED, n_jobs=-1)
        model.fit(normal)
        score_train = -model.decision_function(normal)
        score_test = -model.decision_function(Xte)
        evaluate("isolation_forest", score_train, score_test, start)
    except Exception as e:
        logging.exception("Isolation Forest failed: %s", e)

    # 2. LOF novelty mode allows scoring held-out rows.
    try:
        start = time.perf_counter()
        n = min(max_lof, len(normal))
        lof_train = normal
        if len(normal) > n:
            lof_train = normal[rng.choice(len(normal), n, replace=False)]
        model = LocalOutlierFactor(n_neighbors=35, novelty=True, contamination="auto", n_jobs=-1)
        model.fit(lof_train)
        score_train = -model.score_samples(lof_train)
        score_test = -model.score_samples(Xte)
        evaluate("local_outlier_factor", score_train, score_test, start)
    except Exception as e:
        logging.exception("LOF failed: %s", e)

    # 3. One-Class SVM; deliberately smaller fit sample due to high computational cost.
    try:
        start = time.perf_counter()
        n = min(max_svm, len(normal))
        svm_train = normal if len(normal) <= n else normal[rng.choice(len(normal), n, replace=False)]
        model = OneClassSVM(kernel="rbf", gamma="scale", nu=max(prevalence, 0.001), cache_size=2000)
        model.fit(svm_train)
        score_train = -model.decision_function(svm_train).ravel()
        score_test = -model.decision_function(Xte).ravel()
        evaluate("one_class_svm", score_train, score_test, start)
    except Exception as e:
        logging.exception("One-Class SVM failed: %s", e)

    # 4. Autoencoder (PyTorch, optional at runtime)
    try:
        import torch
        from torch import nn
        start = time.perf_counter()
        torch.manual_seed(SEED)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x_train = torch.tensor(normal, dtype=torch.float32)
        class AE(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.encoder = nn.Sequential(nn.Linear(d, 64), nn.ReLU(),
                                             nn.Linear(64, 16), nn.ReLU())
                self.decoder = nn.Sequential(nn.Linear(16, 64), nn.ReLU(),
                                             nn.Linear(64, d))
            def forward(self, x):
                return self.decoder(self.encoder(x))
        model = AE(Xtr.shape[1]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        loss_fn = nn.MSELoss()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x_train), batch_size=1024, shuffle=True
        )
        model.train()
        for epoch in range(20):
            for (batch,) in loader:
                batch = batch.to(device)
                opt.zero_grad()
                loss = loss_fn(model(batch), batch)
                loss.backward()
                opt.step()
        model.eval()
        def reconstruction_error(arr):
            parts = []
            with torch.no_grad():
                for i in range(0, len(arr), 8192):
                    b = torch.tensor(arr[i:i+8192], dtype=torch.float32, device=device)
                    parts.append(((model(b)-b)**2).mean(dim=1).cpu().numpy())
            return np.concatenate(parts)
        score_train = reconstruction_error(normal)
        score_test = reconstruction_error(Xte)
        evaluate("autoencoder", score_train, score_test, start)
    except ImportError:
        logging.warning("Autoencoder SKIPPED: PyTorch is not installed.")
    except Exception as e:
        logging.exception("Autoencoder failed: %s", e)

    # 5. GMM with diagonal covariance for stability in 30 dimensions.
    try:
        start = time.perf_counter()
        n = min(max_normal, len(normal))
        gmm_train = normal if len(normal) <= n else normal[rng.choice(len(normal), n, replace=False)]
        model = GaussianMixture(n_components=5, covariance_type="diag",
                                reg_covar=1e-5, random_state=SEED, max_iter=200)
        model.fit(gmm_train)
        score_train = -model.score_samples(gmm_train)
        score_test = -model.score_samples(Xte)
        evaluate("gaussian_mixture_model", score_train, score_test, start)
    except Exception as e:
        logging.exception("GMM failed: %s", e)

    return rows, curves


def fit_supervised_models(Xtr, Xte, ytr, yte, out_dir, max_train):
    rows, curves = [], []
    rng = np.random.default_rng(SEED)
    if len(ytr) > max_train:
        # Keep all positive cases and sample negatives to cap runtime.
        pos_idx = np.flatnonzero(ytr == 1)
        neg_idx = np.flatnonzero(ytr == 0)
        keep_neg = min(len(neg_idx), max(1, max_train - len(pos_idx)))
        chosen = np.concatenate([pos_idx, rng.choice(neg_idx, keep_neg, replace=False)])
        chosen.sort()
        Xfit, yfit = Xtr[chosen], ytr[chosen]
    else:
        Xfit, yfit = Xtr, ytr
    pos_weight = max(1.0, float((yfit == 0).sum() / max((yfit == 1).sum(), 1)))

    models = []

    # 6. LightGBM
    try:
        from lightgbm import LGBMClassifier
        models.append(("lightgbm", LGBMClassifier(
            n_estimators=500, learning_rate=0.05, num_leaves=31,
            class_weight="balanced", random_state=SEED, n_jobs=-1, verbosity=-1
        )))
    except ImportError:
        logging.warning("LightGBM SKIPPED: package not installed.")

    # 7. XGBoost
    try:
        from xgboost import XGBClassifier
        models.append(("xgboost", XGBClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            scale_pos_weight=pos_weight, eval_metric="aucpr",
            random_state=SEED, n_jobs=-1
        )))
    except ImportError:
        logging.warning("XGBoost SKIPPED: package not installed.")

    # 8. CatBoost
    try:
        from catboost import CatBoostClassifier
        models.append(("catboost", CatBoostClassifier(
            iterations=500, depth=6, learning_rate=0.05,
            auto_class_weights="Balanced", verbose=False, random_seed=SEED,
            thread_count=-1
        )))
    except ImportError:
        logging.warning("CatBoost SKIPPED: package not installed.")

    # 9. Random Forest
    models.append(("random_forest", RandomForestClassifier(
        n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample",
        random_state=SEED, n_jobs=-1
    )))

    # 10. Logistic Regression
    models.append(("logistic_regression", LogisticRegression(
        max_iter=2000, class_weight="balanced", solver="lbfgs",
        random_state=SEED
    )))

    for name, model in models:
        try:
            start = time.perf_counter()
            model.fit(Xfit, yfit)
            if hasattr(model, "predict_proba"):
                scores = model.predict_proba(Xte)[:, 1]
            else:
                raw = model.decision_function(Xte)
                scores = (raw - raw.min()) / (raw.max() - raw.min() + 1e-12)
            # Standard benchmark threshold; threshold tuning should be a separate validation experiment.
            threshold = 0.5
            elapsed = time.perf_counter() - start
            row, pred = metrics_at_threshold(name, yte, scores, threshold, elapsed, "supervised")
            rows.append(row)
            save_prediction(out_dir, name, yte, scores, pred, "supervised")
            p, r, _ = precision_recall_curve(yte, scores)
            fpr, tpr, _ = roc_curve(yte, scores)
            curves.append((name, p, r, fpr, tpr))
            logging.info("%s | PR-AUC=%.5f ROC-AUC=%.5f P=%.4f R=%.4f F1=%.4f",
                         name, row["average_precision_PR_AUC"], row["roc_auc"],
                         row["precision"], row["recall"], row["f1"])
        except Exception as e:
            logging.exception("%s failed: %s", name, e)
    return rows, curves


def plot_curves(curves, out_dir):
    if not curves:
        return
    fig, ax = plt.subplots(figsize=(10, 7))
    for name, p, r, _, _ in curves:
        ax.plot(r, p, label=name)
    ax.set(title="Precision–Recall Curves", xlabel="Recall", ylabel="Precision")
    ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "precision_recall_curves.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    for name, _, _, fpr, tpr in curves:
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.set(title="ROC Curves", xlabel="False Positive Rate", ylabel="True Positive Rate")
    ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "roc_curves.png", dpi=180); plt.close(fig)


def plot_confusion_matrices(result_rows, out_dir):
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


def main():
    parser = argparse.ArgumentParser(description="Run ten credit-card fraud algorithms.")
    parser.add_argument("--data", required=True, help="Path to creditcard.csv")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--max-normal-train", type=int, default=50000)
    parser.add_argument("--max-lof-train", type=int, default=20000)
    parser.add_argument("--max-svm-train", type=int, default=10000)
    parser.add_argument("--max-supervised-train", type=int, default=200000)
    args = parser.parse_args()

    out_dir = Path(args.output)
    setup_logging(out_dir)
    warnings.filterwarnings("ignore", category=UserWarning)

    df = load_and_validate(Path(args.data))
    y = df[TARGET].to_numpy()
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=args.test_size, random_state=SEED, stratify=y
    )
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    ytr, yte = y[train_idx], y[test_idx]
    Xtr, Xte, _ = make_features(train_df, test_df)

    logging.info("Train=%d Test=%d | train fraud=%d test fraud=%d",
                 len(ytr), len(yte), int(ytr.sum()), int(yte.sum()))

    unsup_rows, unsup_curves = fit_unsupervised_models(
        Xtr, Xte, ytr, yte, out_dir,
        args.max_normal_train, args.max_lof_train, args.max_svm_train
    )
    sup_rows, sup_curves = fit_supervised_models(
        Xtr, Xte, ytr, yte, out_dir, args.max_supervised_train
    )

    results = pd.DataFrame(unsup_rows + sup_rows)
    if not results.empty:
        results = results.sort_values("average_precision_PR_AUC", ascending=False)
        results.to_csv(out_dir / "model_comparison.csv", index=False)
        logging.info("Saved comparison table: %s", out_dir / "model_comparison.csv")
    else:
        logging.error("No models completed successfully.")

    plot_curves(unsup_curves + sup_curves, out_dir)
    plot_confusion_matrices(unsup_rows + sup_rows, out_dir)
    logging.info("Finished. Review results and run_log.txt in %s", out_dir.resolve())


if __name__ == "__main__":
    main()
