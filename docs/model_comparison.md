# Model Comparison — Actual Experimental Results

All values in this report are taken verbatim from the executed benchmark outputs preserved in `results/`:

- [`results/model_comparison.csv`](../results/model_comparison.csv)
- [`results/run_log.txt`](../results/run_log.txt)
- [`results/precision_recall_curves.png`](../results/precision_recall_curves.png)
- [`results/roc_curves.png`](../results/roc_curves.png)
- [`results/confusion_matrices.png`](../results/confusion_matrices.png)
- Per-model prediction files: `results/predictions_<algorithm>.csv` (56,962 rows each)

No results were fabricated or re-estimated.

## Experimental Run Summary

Recorded in [`results/run_log.txt`](../results/run_log.txt) (executed `2026-12-22 11:44:36`–`11:45:10`):

- **Dataset:** `..\creditcard.csv` — shape `(284807, 31)`, `284,315` legitimate (`Class=0`), `492` fraud (`Class=1`).
- **Split:** Stratified 80/20 (`random_state=42`):
  - Training: `227,845` rows (`394` fraud, prevalence `0.001729`).
  - Test: `56,962` rows (`56,864` legitimate, `98` fraud).
- **Unsupervised training subset:** `10,000` normal (`Class=0`) rows logged (`--max-normal-train 10000`). While `run_log.txt` does not print the individual sub-caps, reproducing `model_comparison.csv` to 12 decimal places confirms the saved run used `--max-normal-train 10000 --max-lof-train 3000 --max-svm-train 2000 --max-supervised-train 100000` (so Isolation Forest, Autoencoder, and GMM used `10,000` normal rows; LOF used `3,000`; One-Class SVM used `2,000`; supervised models used `100,000` training rows including all `394` fraud cases).
- **Status:** All 10 algorithms completed with status `OK`.

## Ranked Results Table (Sorted by PR-AUC)

| Rank | Algorithm | Type | PR-AUC (AP) | ROC-AUC | Precision | Recall | F1 | Threshold | TN | FP | FN | TP | Alerts | Time (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `lightgbm` | supervised | **0.88500** | **0.98278** | 0.8317 | 0.8571 | **0.8442** | 0.50000 | 56,847 | 17 | 14 | 84 | 101 | 1.14 |
| 2 | `xgboost` | supervised | 0.88161 | 0.98190 | 0.7727 | 0.8673 | 0.8173 | 0.50000 | 56,839 | 25 | 13 | 85 | 110 | 1.50 |
| 3 | `random_forest` | supervised | 0.85635 | 0.96774 | **0.8696** | 0.8163 | 0.8421 | 0.50000 | 56,852 | **12** | 18 | 80 | 92 | 18.82 |
| 4 | `catboost` | supervised | 0.85582 | 0.97559 | 0.6825 | 0.8776 | 0.7679 | 0.50000 | 56,824 | 40 | 12 | 86 | 126 | 3.83 |
| 5 | `logistic_regression` | supervised | 0.71691 | 0.97117 | 0.0596 | **0.9184** | 0.1119 | 0.50000 | 55,443 | 1,421 | **8** | **90** | 1,511 | **0.13** |
| 6 | `local_outlier_factor` | unsupervised | 0.42357 | 0.94887 | 0.3266 | 0.6633 | 0.4377 | 3.10884 | 56,730 | 134 | 33 | 65 | 199 | 0.24 |
| 7 | `gaussian_mixture_model` | unsupervised | 0.41162 | 0.96501 | 0.4126 | 0.6020 | 0.4896 | 102.88752 | 56,780 | 84 | 39 | 59 | 143 | 0.21 |
| 8 | `one_class_svm` | unsupervised | 0.27827 | 0.95814 | 0.0193 | 0.9082 | 0.0379 | 0.00041 | 52,350 | 4,514 | 9 | 89 | 4,603 | 0.49 |
| 9 | `autoencoder` | unsupervised | 0.26133 | 0.95496 | 0.2674 | 0.4694 | 0.3407 | 9.39534 | 56,738 | 126 | 52 | 46 | 172 | 1.64 |
| 10 | `isolation_forest` | unsupervised | 0.15535 | 0.95501 | 0.2458 | 0.2959 | 0.2685 | 0.14667 | 56,775 | 89 | 69 | 29 | 118 | 0.96 |

*Bold values denote the best value in each metric column (lowest FP/FN/runtime, highest PR-AUC/ROC-AUC/Precision/Recall/F1/TP).*

## Metric-by-Metric Analysis

### PR-AUC (Average Precision — Primary Ranking Metric)
- **Strongest:** **LightGBM** (`0.88500`) narrowly leads **XGBoost** (`0.88161`, gap `0.00339`), followed closely by **Random Forest** (`0.85635`) and **CatBoost** (`0.85582`).
- **Mid-tier:** **Logistic Regression** (`0.71691`) trails the tree ensembles by `0.13891`–`0.16809`, confirming non-linear interactions matter for high-precision ranking.
- **Unsupervised gap:** There is a sharp drop from supervised to unsupervised models. Even the strongest unsupervised model (**LOF**, `0.42357`) and **GMM** (`0.41162`) score roughly half of LightGBM's PR-AUC, while **Isolation Forest** (`0.15535`) is the weakest overall (`0.72965` below LightGBM).

### ROC-AUC
- Every model achieves ROC-AUC between **`0.94887` and `0.98278`**, illustrating why ROC-AUC alone can obscure huge practical differences under `0.1727%` fraud prevalence.
- **Strongest:** **LightGBM** (`0.98278`) and **XGBoost** (`0.98190`), followed by **CatBoost** (`0.97559`), **Logistic Regression** (`0.97117`), and **Random Forest** (`0.96774`).
- **Weakest:** **LOF** (`0.94887`), despite holding the highest unsupervised PR-AUC (`0.42357`). This divergence occurs because LOF separates extreme fraud clusters well at the very top of the ranking (boosting PR-AUC) while struggling with tail ordering across distant normal transactions (lowering ROC-AUC).

### Precision & False-Positive Workload
- **Strongest:** **Random Forest** (`0.8696`, `12` FP / `92` alerts), followed by **LightGBM** (`0.8317`, `17` FP / `101` alerts) and **XGBoost** (`0.7727`, `25` FP / `110` alerts).
- **Weakest:** **One-Class SVM** (`0.0193`, `4,514` FP / `4,603` alerts) and **Logistic Regression** (`0.0596`, `1,421` FP / `1,511` alerts). Both trigger heavy false-positive workloads at their reported thresholds. Among unsupervised models with usable alert volumes, **GMM** achieved the highest precision (`0.4126`, `84` FP / `143` alerts).

### Recall (Fraud Detection Rate out of 98 Test Frauds)
- **Strongest:** **Logistic Regression** (`0.9184`, `90/98` caught, `8` missed) and **One-Class SVM** (`0.9082`, `89/98` caught, `9` missed) — though both achieve this by flooding the system with false alarms. Among precision-balanced models, **CatBoost** leads (`0.8776`, `86/98`), ahead of **XGBoost** (`0.8673`, `85/98`), **LightGBM** (`0.8571`, `84/98`), and **Random Forest** (`0.8163`, `80/98`).
- **Weakest:** **Isolation Forest** (`0.2959`, only `29/98` caught, `69` missed) and **Autoencoder** (`0.4694`, `46/98` caught, `52` missed).

### F1-Score (Balanced Precision–Recall at Reported Thresholds)
- **Strongest:** **LightGBM** (`0.8442`) narrowly edges out **Random Forest** (`0.8421`, difference `0.0021`), followed by **XGBoost** (`0.8173`) and **CatBoost** (`0.7679`).
- **Best unsupervised:** **GMM** (`0.4896`) outperforms **LOF** (`0.4377`) at the benchmark quantile threshold because of its higher precision (`0.4126` vs `0.3266`).
- **Weakest:** **One-Class SVM** (`0.0379`) and **Logistic Regression** (`0.1119`), both penalized severely by balanced weighting / boundary threshold placement producing thousands of false positives.

## Visual Comparisons

### Precision–Recall Curves
![Precision–Recall Curves](../results/precision_recall_curves.png)

The four supervised tree ensembles (`lightgbm`, `xgboost`, `random_forest`, `catboost`) stay near `precision ≈ 1.0` until roughly `recall = 0.65–0.75`, clearly separating themselves from `logistic_regression` (which drops around `recall = 0.80` after an initial jagged dip) and all five unsupervised methods (which decline steadily below `precision = 0.60`).

### ROC Curves
![ROC Curves](../results/roc_curves.png)

All ten curves cluster tightly in the upper-left corner (`TPR > 0.83` at very low `FPR`), visually demonstrating why ROC curves alone give an overly optimistic view of model separation on severely imbalanced fraud data compared to PR curves.

### Confusion Matrices
![Confusion Matrices](../results/confusion_matrices.png)

The 5×2 grid directly visualizes the operational trade-off at each model's reported threshold: `lightgbm` (`17` FP, `14` FN), `random_forest` (`12` FP, `18` FN), and `xgboost` (`25` FP, `13` FN) balance both error types cleanly, whereas `one_class_svm` (`4,514` FP, `9` FN) and `logistic_regression` (`1,421` FP, `8` FN) push alerts drastically upward.

## Key Takeaways & Caveats

1. **Best overall benchmark model:** **LightGBM** (`PR-AUC=0.88500`, `ROC-AUC=0.98278`, `F1=0.8442`, `1.14s`).
2. **Best precision / lowest false-positive workload:** **Random Forest** (`Precision=0.8696`, `12` FP), at the cost of slower training (`18.82s`) and 6 fewer frauds caught than CatBoost.
3. **Best unsupervised models:** **LOF** by ranking (`PR-AUC=0.42357`) and **GMM** by operating-point balance (`ROC-AUC=0.96501`, `Precision=0.4126`, `F1=0.4896`).
4. **Threshold sensitivity matters:** **Logistic Regression** (`PR-AUC=0.71691`, `ROC-AUC=0.97117`) and **One-Class SVM** (`ROC-AUC=0.95814`) have substantially stronger ranking ability than their default-threshold F1 scores (`0.1119` and `0.0379`) suggest; validation-set threshold tuning would materially reduce their false positives.
5. **Unsupervised sample caps:** The saved unsupervised results reflect `10,000` normal rows for Isolation Forest, Autoencoder, and GMM, `3,000` for LOF, and `2,000` for One-Class SVM. Running with higher caps (e.g., `src/run_all.py` defaults) shifts unsupervised metrics and runtimes (for example, LOF reaches `PR-AUC=0.53351` at `10,000` normal rows, while One-Class SVM shifts to `PR-AUC=0.24827` at `10,000` normal rows).
