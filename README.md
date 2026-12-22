# Credit Card Fraud Detection with 10 Machine Learning Algorithms

A reproducible machine learning research project comparing five unsupervised/novelty-detection methods and five supervised classifiers on the European credit card transaction dataset (`creditcard.csv`).

## Research Objective

This project benchmarks ten widely used anomaly-detection and binary-classification algorithms under an identical, leak-free evaluation pipeline to answer:

1. How accurately do unsupervised methods trained solely on legitimate transactions (`Class = 0`) detect rare credit card fraud compared to class-weighted supervised models?
2. Which algorithms achieve the strongest ranking quality (PR-AUC, ROC-AUC) and practical operating-point trade-offs (precision, recall, F1, false-positive workload) under extreme class imbalance (`0.1727%` fraud)?
3. How sensitive are operating-point metrics to fixed benchmark thresholds versus ranking quality?

## Dataset Description

- **File:** `creditcard.csv` (stored locally at `D:\G140A001\creditcard.csv`; **excluded from GitHub** via `.gitignore`).
- **Expected columns (31 total):** `Time`, anonymized PCA components `V1`–`V28`, `Amount`, and binary target `Class` (`0` = legitimate, `1` = fraud).
- **License & privacy note:** Do not commit `creditcard.csv` to version control. Supply its path at runtime using `--data`.

## Exploratory Data Analysis (EDA) Summary

Computed directly on `D:\G140A001\creditcard.csv` (matching the input logged in [`results/run_log.txt`](results/run_log.txt)):

| Property | Value |
|---|---|
| Total rows × columns | `284,807 × 31` |
| Missing values | `0` |
| Exact duplicate rows | `1,081` (retained in baseline run) |
| Legitimate (`Class = 0`) | `284,315` (`99.8273%`) |
| Fraud (`Class = 1`) | `492` (`0.1727%`) |
| Imbalance ratio | `~577.9 : 1` (legitimate : fraud) |
| `Time` range | `0.0` – `172,792.0` s (`~48.0` hours) |
| `Amount` — Overall | mean `88.35`, median `22.00`, std `250.12`, min `0.00`, max `25,691.16` |
| `Amount` — Legitimate | mean `88.29`, median `22.00`, std `250.11`, IQR `5.65–77.05`, max `25,691.16` |
| `Amount` — Fraud | mean `122.21`, median `9.25`, std `256.68`, IQR `1.00–105.89`, max `2,125.87` |

**Preprocessing applied in the pipeline (fitted on training data only):**
- Non-negativity, schema, and finiteness validation on all 31 columns.
- `np.log1p(Amount)` to reduce right skew.
- `StandardScaler` fitted strictly on the training split and applied to both splits (`float32`).

## The 10 Algorithms

Each algorithm lives in its own standalone module inside `algorithms/` and shares common utilities in [`algorithms/utils.py`](algorithms/utils.py). Detailed implementation notes are in [`docs/algorithm_explanations.md`](docs/algorithm_explanations.md).

### Unsupervised / Novelty Detection (trained on `Class = 0` only)
1. [Isolation Forest](algorithms/01_isolation_forest.py) (`01_isolation_forest.py`)
2. [Local Outlier Factor (LOF, novelty mode)](algorithms/02_local_outlier_factor.py) (`02_local_outlier_factor.py`)
3. [One-Class SVM (RBF kernel)](algorithms/03_one_class_svm.py) (`03_one_class_svm.py`)
4. [Autoencoder (PyTorch MLP)](algorithms/04_autoencoder.py) (`04_autoencoder.py`)
5. [Gaussian Mixture Model (GMM, diagonal covariance)](algorithms/05_gaussian_mixture_model.py) (`05_gaussian_mixture_model.py`)

### Supervised Classification (trained with class imbalance weighting)
6. [LightGBM](algorithms/06_lightgbm.py) (`06_lightgbm.py`)
7. [XGBoost](algorithms/07_xgboost.py) (`07_xgboost.py`)
8. [CatBoost](algorithms/08_catboost.py) (`08_catboost.py`)
9. [Random Forest](algorithms/09_random_forest.py) (`09_random_forest.py`)
10. [Logistic Regression](algorithms/10_logistic_regression.py) (`10_logistic_regression.py`)

## Project Directory Structure

```text
CreditCardFraudDetection/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── algorithms/
│   ├── __init__.py
│   ├── utils.py
│   ├── 01_isolation_forest.py
│   ├── 02_local_outlier_factor.py
│   ├── 03_one_class_svm.py
│   ├── 04_autoencoder.py
│   ├── 05_gaussian_mixture_model.py
│   ├── 06_lightgbm.py
│   ├── 07_xgboost.py
│   ├── 08_catboost.py
│   ├── 09_random_forest.py
│   └── 10_logistic_regression.py
├── docs/
│   ├── algorithm_explanations.md
│   ├── methodology.md
│   ├── model_comparison.md
│   └── reference.md
├── src/
│   └── run_all.py
└── results/
    ├── model_comparison.csv
    ├── precision_recall_curves.png
    ├── roc_curves.png
    ├── confusion_matrices.png
    ├── run_log.txt
    └── predictions_<algorithm>.csv  (10 files)
```

## Installation (Windows PowerShell)

```powershell
cd D:\G140A001\CreditCardFraudDetection
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If default `torch` installation fails on your machine, install the appropriate CPU/CUDA build via https://pytorch.org/get-started/locally/. Optional packages (`torch`, `lightgbm`, `xgboost`, `catboost`) are safely handled: if missing, the corresponding algorithm is logged as `SKIPPED`.

## Execution Commands

### Run all 10 algorithms (main runner)

`src/run_all.py` imports and executes all ten modules in `algorithms/` using the shared seed (`42`) and saves comparison metrics, curves, confusion matrices, prediction CSVs, and logs under `--output`.

```powershell
# Full run (uses CLI defaults: max-normal-train=50000, max-lof-train=20000, max-svm-train=10000, max-supervised-train=200000)
python .\src\run_all.py --data ..\creditcard.csv

# Reproduce the exact saved results/ benchmark (writes to a separate folder to preserve existing results/)
python .\src\run_all.py --data ..\creditcard.csv --output results_rerun --max-normal-train 10000 --max-lof-train 3000 --max-svm-train 2000 --max-supervised-train 100000
```

### Run an individual algorithm standalone

```powershell
python .\algorithms\06_lightgbm.py --data ..\creditcard.csv --output results_single
python .\algorithms\01_isolation_forest.py --data ..\creditcard.csv --output results_single --max-normal-train 10000
```

## Evaluation Metrics

- **Split strategy:** Stratified 80/20 split (`random_state=42`) producing `227,845` training rows (`394` fraud, prevalence `0.001729`) and `56,962` test rows (`56,864` legitimate, `98` fraud).
- **Primary metric — PR-AUC (Average Precision):** Preferred over accuracy and ROC-AUC under severe imbalance because it directly reflects fraud precision across recall levels.
- **Secondary metrics:** ROC-AUC, precision, recall, F1-score, alert count, confusion-matrix counts (`TN`, `FP`, `FN`, `TP`), and wall-clock runtime (`seconds`).
- **Threshold rules:**
  - *Unsupervised models:* `(1 - training_fraud_prevalence)` quantile of **training-normal** anomaly scores (no test-label leakage).
  - *Supervised models:* fixed benchmark threshold `0.5` on predicted fraud probabilities.

## Actual Experimental Results

Values below are taken verbatim from [`results/model_comparison.csv`](results/model_comparison.csv) and [`results/run_log.txt`](results/run_log.txt) (full analysis in [`docs/model_comparison.md`](docs/model_comparison.md)). In this saved run, `run_log.txt` recorded `10,000` normal training rows (`--max-normal-train 10000`); exact reproduction confirmed `--max-lof-train 3000`, `--max-svm-train 2000`, and `--max-supervised-train 100000`. All 10 algorithms completed with status `OK`.

| Rank | Algorithm | Type | PR-AUC | ROC-AUC | Precision | Recall | F1 | FP | FN | TP | Time (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `lightgbm` | supervised | **0.88500** | **0.98278** | 0.8317 | 0.8571 | **0.8442** | 17 | 14 | 84 | 1.14 |
| 2 | `xgboost` | supervised | 0.88161 | 0.98190 | 0.7727 | 0.8673 | 0.8173 | 25 | 13 | 85 | 1.50 |
| 3 | `random_forest` | supervised | 0.85635 | 0.96774 | **0.8696** | 0.8163 | 0.8421 | **12** | 18 | 80 | 18.82 |
| 4 | `catboost` | supervised | 0.85582 | 0.97559 | 0.6825 | 0.8776 | 0.7679 | 40 | 12 | 86 | 3.83 |
| 5 | `logistic_regression` | supervised | 0.71691 | 0.97117 | 0.0596 | **0.9184** | 0.1119 | 1,421 | **8** | **90** | **0.13** |
| 6 | `local_outlier_factor` | unsupervised | 0.42357 | 0.94887 | 0.3266 | 0.6633 | 0.4377 | 134 | 33 | 65 | 0.24 |
| 7 | `gaussian_mixture_model` | unsupervised | 0.41162 | 0.96501 | 0.4126 | 0.6020 | 0.4896 | 84 | 39 | 59 | 0.21 |
| 8 | `one_class_svm` | unsupervised | 0.27827 | 0.95814 | 0.0193 | 0.9082 | 0.0379 | 4,514 | 9 | 89 | 0.49 |
| 9 | `autoencoder` | unsupervised | 0.26133 | 0.95496 | 0.2674 | 0.4694 | 0.3407 | 126 | 52 | 46 | 1.64 |
| 10 | `isolation_forest` | unsupervised | 0.15535 | 0.95501 | 0.2458 | 0.2959 | 0.2685 | 89 | 69 | 29 | 0.96 |

**Summary:**
- **Strongest overall:** `lightgbm` (`PR-AUC=0.88500`, `ROC-AUC=0.98278`, `F1=0.8442`), narrowly ahead of `xgboost` (`PR-AUC=0.88161`) and `random_forest` (`PR-AUC=0.85635`, highest precision `0.8696`).
- **Best unsupervised:** `local_outlier_factor` by PR-AUC (`0.42357`) and `gaussian_mixture_model` by ROC-AUC (`0.96501`), precision (`0.4126`), and F1 (`0.4896`).
- **Weakest operating points:** `isolation_forest` on PR-AUC (`0.15535`) and recall (`0.2959`); `one_class_svm` (`F1=0.0379`, `4,514` FP) and `logistic_regression` (`F1=0.1119`, `1,421` FP) at their un-tuned benchmark thresholds.

## Visualizations

| Precision–Recall Curves | ROC Curves |
|---|---|
| ![Precision–Recall Curves](results/precision_recall_curves.png) | ![ROC Curves](results/roc_curves.png) |

### Confusion Matrices
![Confusion Matrices](results/confusion_matrices.png)

## Research Limitations

- **Random stratified split vs. temporal validation:** The 80/20 stratified split preserves class ratios for reproducible benchmarking but does not evaluate future-time generalization across concept drift. A chronological split on `Time` is recommended as follow-up work.
- **Duplicate rows retained:** `1,081` exact duplicate rows exist in `creditcard.csv` and were kept in this baseline run; duplicates shared across train/test splits can modestly inflate supervised evaluation metrics.
- **Un-tuned operating thresholds:** Supervised models use `0.5` and unsupervised models use the training-normal `(1 - prevalence)` quantile. Balanced class weighting shifts Logistic Regression probabilities upward, and in-sample boundary distances shift One-Class SVM thresholds near zero, causing excessive false positives without validation-set threshold tuning.
- **Subsample caps in the saved run:** The saved benchmark used `10,000` normal rows for Isolation Forest, Autoencoder, and GMM, `3,000` for LOF, `2,000` for One-Class SVM, and `100,000` training rows (including all `394` fraud cases) for the supervised suite. Larger subsets change both accuracy and runtime characteristics (especially for LOF and One-Class SVM).
- **Interpretation caveat:** An anomaly is not automatically fraud — anomaly scores serve as investigation signals requiring domain validation.

## References & Attribution

This project is an independent, modular implementation informed by the algorithm-guide organization and topic selection of:

- **8wingflying — CreditCardAnomalyDetection (`algorithms/`):** https://github.com/8wingflying/CreditCardAnomalyDetection/tree/main/algorithms

Additional attribution details are provided in [`docs/reference.md`](docs/reference.md). It does not copy source files from that repository or claim to reproduce its exact hyperparameters or experimental outputs.

## License

This repository is licensed under the [MIT License](LICENSE).
