# Credit Card Fraud Detection Using 10 Machine Learning Algorithms

**Comparative Analysis of Supervised and Unsupervised Learning Approaches for Imbalanced Transaction Data**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-%3E%3D2.1-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-%3E%3D1.26-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%3E%3D1.4-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.2-EE4C2C?logo=pytorch&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-%3E%3D4.3-2E7D32)
![XGBoost](https://img.shields.io/badge/XGBoost-%3E%3D2.0-189AB4)
![CatBoost](https://img.shields.io/badge/CatBoost-%3E%3D1.2-FFCC00?logoColor=black)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

An independent, reproducible benchmark evaluating **five unsupervised/novelty-detection methods** and **five supervised classifiers** on the European credit card transaction dataset (`creditcard.csv`) under a shared, leak-free experimental pipeline.

---

## Table of Contents

- [Research Objective](#research-objective)
- [Dataset Description](#dataset-description)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Methodology and Experimental Workflow](#methodology-and-experimental-workflow)
- [Ten Machine Learning Algorithms](#ten-machine-learning-algorithms)
- [Model Evaluation](#model-evaluation)
- [Actual Experimental Results](#actual-experimental-results)
- [Visual Results](#visual-results)
- [Repository Structure](#repository-structure)
- [Installation and Execution](#installation-and-execution)
- [Research Conclusion](#research-conclusion)
- [References](#references)

---

## Research Objective

This study investigates credit card fraud detection under severe class imbalance (`0.1727%` fraud) through five concrete objectives:

1. **Detect fraudulent credit card transactions** using ten distinct machine learning models implemented as standalone, reproducible modules.
2. **Compare 10 machine learning algorithms** spanning five unsupervised/novelty-detection approaches (trained only on legitimate transactions) and five supervised classifiers (trained with class imbalance weighting).
3. **Investigate the effect of extreme class imbalance** (`577.88 : 1` legitimate-to-fraud ratio) on score distributions, alert volumes, and operating thresholds.
4. **Evaluate models using appropriate classification metrics** — prioritizing Precision–Recall AUC (`PR-AUC`) and Recall alongside Precision, F1-score, ROC-AUC, and confusion matrices rather than accuracy.
5. **Identify the strongest-performing approaches** based strictly on actual computed experimental results recorded in [`results/model_comparison.csv`](results/model_comparison.csv).

---

## Dataset Description

The experiments use the European credit card transaction dataset (`creditcard.csv`), which contains **31 numerical columns**: `Time` (seconds elapsed since the first transaction), 28 anonymized PCA-transformed components (`V1`–`V28`), `Amount` (transaction amount), and binary target `Class` (`0` = legitimate, `1` = fraudulent).

> **Data privacy note:** The original `creditcard.csv` file is **not uploaded to GitHub** and is explicitly excluded via [`.gitignore`](.gitignore) because it contains sensitive transaction data. Place the dataset locally and pass its path at runtime using `--data`.

### Original vs. Post-Deduplication vs. Benchmark Counts

| Dataset View | Total Rows | Columns | Legitimate (`Class = 0`) | Fraudulent (`Class = 1`) | Fraud % | Imbalance Ratio (Legit : Fraud) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original `creditcard.csv` (EDA baseline)** | `284,807` | `31` | `284,315` (`99.8273%`) | `492` (`0.1727%`) | `0.1727%` | `577.88 : 1` |
| **Post-deduplication view (EDA check only)** | `283,726` | `31` | `283,253` (`99.8333%`) | `473` (`0.1667%`) | `0.1667%` | `598.84 : 1` |
| **Saved ML benchmark input ([`results/run_log.txt`](results/run_log.txt))** | `284,807` | `31` | `284,315` (`99.8273%`) | `492` (`0.1727%`) | `0.1727%` | `577.88 : 1` |
| — Stratified train split (`80%`, `random_state=42`) | `227,845` | `30` features + `Class` | `227,451` | `394` | `0.1729%` | `577.29 : 1` |
| — Stratified test split (`20%`, `random_state=42`) | `56,962` | `30` features + `Class` | `56,864` | `98` | `0.1720%` | `580.24 : 1` |

*Data quality summary on the original `284,807` rows:* **0 missing values**, **0 infinite values**, **0 negative `Amount` or `Time` values**, **0 conflicting labels** across identical feature vectors, and **1,081 extra exact duplicate rows** (`0.3796%`: `1,062` legitimate and `19` fraudulent; `1,854` total rows involved across `773` duplicate groups). The saved baseline ML run retained these exact duplicates; deduplicating before splitting is recommended in future experiments.

---

## Exploratory Data Analysis

The following verified findings summarize the EDA conducted on the original `creditcard.csv` (`284,807 × 31`):

| EDA Dimension | Verified Finding |
| --- | --- |
| **Class imbalance** | `284,315` legitimate (`99.8273%`) vs. `492` fraudulent (`0.1727%`) — ratio **`577.88 : 1`**. A trivial all-legitimate classifier reaches `99.83%` accuracy while detecting `0%` of fraud. |
| **Exact duplicates** | **`1,081` extra exact duplicate rows** (`0.3796%`): `1,062` legitimate and `19` fraudulent. Removing them yields `283,726` unique rows (`473` fraud, `598.84 : 1`). |
| **`Amount` distribution** | Strongly right-skewed (**skewness = `16.98`**, excess kurtosis = `845.09`). Overall: mean `88.35`, median `22.00`, std `250.12`, Q1 `5.60`, Q3 `77.17`, min `0.00`, max `25,691.16`. **Legitimate** vs. **Fraud**: mean `88.29` vs. `122.21`, median `22.00` vs. `9.25`, Q3 `77.05` vs. `105.89`, max `25,691.16` vs. `2,125.87`. **`36.79%`** of fraud (`181/492`) is `<= 1.00` and **`5.49%`** (`27/492`) is `0.00` (vs. `0.63%` legitimate). |
| **`Time` distribution** | Spans `0.0`–`172,792.0` s (`~48.00` hours; two consecutive 24-hour cycles), mean `94,813.86`, median `84,692.00`, std `47,488.15`, skewness `-0.04`, kurtosis `-1.29`. Fraud rate peaks at **Hour 02** (`Time / 3600 mod 24`): `57 / 3,328` (**`1.7127%`**, nearly `10×` the overall rate), elevated on both cycles (Day 1: `21 / 1,576`, Day 2: `36 / 1,752`). |
| **PCA features (`V1`–`V28`)** | Centered near `0.00` with mutually orthogonal (uncorrelated) columns; standard deviation decreases from `V1` (`1.9587`) to `V28` (`0.3301`). Several components are extremely heavy-tailed — notably `V28` (skewness `11.19`, kurtosis `933.40`), `V23` (`440.09` kurtosis), and `V7` (`405.61` kurtosis). |
| **Correlations with `Class`** | Strongest **negative**: `V17` (`-0.3265`), `V14` (`-0.3025`), `V12` (`-0.2606`), `V10` (`-0.2169`), `V16` (`-0.1965`), `V3` (`-0.1930`), `V7` (`-0.1873`). Strongest **positive**: `V11` (`+0.1549`), `V4` (`+0.1334`), `V2` (`+0.0913`). Linear correlation with `Time` (`-0.0123`) and `Amount` (`+0.0056`) is near zero. |
| **IQR outlier analysis** | Using global Tukey fences `[Q1 − 1.5×IQR, Q3 + 1.5×IQR]` across the 30 numerical features: **`138,473` rows (`48.62%`)** are flagged in at least one feature, including **`477` of `492` fraudulent rows (`96.95%`)**. Fraudulent rows average **`12.66`** outlier features (median `13.0`) vs. **`1.28`** (median `0.0`) for legitimate rows. Top features by fraud outlier rate: `V14` (`87.40%`), `V12` (`83.13%`), `V10` (`81.10%`), `V17` (`80.69%`), `V16` (`71.34%`). |

**Why fraud-related outliers were retained:** In fraud detection, extreme values are the signal rather than data-entry noise. Automatically dropping all IQR-flagged rows would remove nearly half of the dataset (`48.62%`) and **erase `96.95%` of all fraudulent transactions (`477 / 492`)**. Accordingly, all observations were preserved, and heavy skew in `Amount` was stabilized using `np.log1p(Amount)` prior to scaling.

*(Note: Full standalone EDA scripts and plots are maintained outside this repository and are therefore not embedded below.)*

---

## Methodology and Experimental Workflow

```mermaid
flowchart TD
    A["Dataset (creditcard.csv, local only)"] --> B["Data Inspection (schema, finite, label checks)"]
    B --> C["Data Cleaning (validation; 1,081 duplicates noted & retained)"]
    C --> D["EDA (imbalance, distributions, correlations, IQR)"]
    D --> E["Train/Test Splitting (stratified 80/20, seed=42)"]
    E --> F["Preprocessing (log1p(Amount) + StandardScaler fit on train)"]
    F --> G["10 Algorithm Implementations (5 unsupervised, 5 supervised)"]
    G --> H["Predictions (per-model CSVs on 56,962 test rows)"]
    H --> I["Evaluation Metrics (PR-AUC, ROC-AUC, P, R, F1, CM)"]
    I --> J["Model Comparison (model_comparison.csv & curves)"]
    J --> K["Conclusions & Limitations"]
```

### Actual Pipeline Implementation ([`src/run_all.py`](src/run_all.py) & [`algorithms/utils.py`](algorithms/utils.py))

In the actual Python code, the **stratified 80/20 split precedes transformation and scaling** to prevent data leakage (additional methodology notes are in [`docs/methodology.md`](docs/methodology.md)):

1. **Validation (`load_and_validate`):** Confirms all 31 required columns exist, checks for missing (`NaN`), infinite, or negative `Amount` values, and enforces `Class ∈ {0, 1}`.
2. **Splitting (`split_and_preprocess`):** Stratified 80/20 split (`random_state=42`) producing `227,845` training rows (`394` fraud) and `56,962` test rows (`98` fraud).
3. **Shared Preprocessing (`make_features`):** Applies `np.log1p(Amount)` and fits `StandardScaler` **strictly on training data**, transforming both splits into `float32` matrices of 30 features (`Time`, `V1`–`V28`, `Amount`). Raw `Time` is kept as-is; no SMOTE or cyclical time encoding is applied in this baseline.
4. **Algorithm-Specific Training Configurations:** Algorithms do **not** share identical sample sizes, loss weighting, or threshold rules:
   - **Unsupervised (`01`–`05`):** Trained strictly on legitimate training rows (`Class = 0`) using a shared RNG stream (`seed=42`). Higher anomaly scores are obtained by negating `decision_function` / `score_samples` or taking MSE reconstruction error. Alert thresholds equal the **`(1 − train_prevalence)` quantile** (`0.998271`) of **training-normal** scores (no test-label leakage).
   - **Supervised (`06`–`10`):** Trained with labeled data preserving **all `394` fraud cases**, using algorithm-specific imbalance handling (`class_weight="balanced"`, `scale_pos_weight`, `auto_class_weights="Balanced"`, or `class_weight="balanced_subsample"`). Evaluated at a **fixed benchmark threshold of `0.5`** on predicted fraud probabilities.
   - **Subsample caps in the saved benchmark:** [`results/run_log.txt`](results/run_log.txt) logs `10,000` normal training rows (`--max-normal-train 10000`). Per-model sub-caps recorded in [`docs/algorithm_explanations.md`](docs/algorithm_explanations.md) and [`docs/model_comparison.md`](docs/model_comparison.md) for exact reproduction of `results/model_comparison.csv` are:
     - `10,000` normal rows: Isolation Forest, Autoencoder, GMM
     - `3,000` normal rows: Local Outlier Factor (`--max-lof-train 3000`)
     - `2,000` normal rows: One-Class SVM (`--max-svm-train 2000`)
     - `100,000` labeled rows (incl. all `394` fraud): LightGBM, XGBoost, CatBoost, Random Forest, Logistic Regression (`--max-supervised-train 100000`)
     - *(CLI defaults in `src/run_all.py` are larger: `50,000` / `20,000` / `10,000` / `200,000`.)*

---

## Ten Machine Learning Algorithms

Detailed parameter breakdowns and behavioral notes are available in [`docs/algorithm_explanations.md`](docs/algorithm_explanations.md).

| # | Algorithm | Source Code | Training Approach | Main Implementation Purpose | Evaluation Approach |
| ---: | --- | --- | --- | --- | --- |
| 1 | **Isolation Forest** | [`algorithms/01_isolation_forest.py`](algorithms/01_isolation_forest.py) | Unsupervised (`Class = 0` only; `10,000` rows in saved run) | Random axis-aligned isolation trees (`n_estimators=300`, `contamination="auto"`, `seed=42`); negates `decision_function()` | Training-normal `(1 − prevalence)` quantile threshold (`0.14667`) |
| 2 | **Local Outlier Factor (LOF)** | [`algorithms/02_local_outlier_factor.py`](algorithms/02_local_outlier_factor.py) | Unsupervised novelty mode (`Class = 0` only; `3,000` rows in saved run) | Local density deviation via `n_neighbors=35`, `novelty=True`; negates `score_samples()` | Training-normal `(1 − prevalence)` quantile threshold (`3.10884`) |
| 3 | **One-Class SVM** | [`algorithms/03_one_class_svm.py`](algorithms/03_one_class_svm.py) | Unsupervised (`Class = 0` only; `2,000` rows in saved run) | RBF-kernel boundary (`gamma="scale"`, `nu=max(prevalence, 0.001)`, `cache_size=2000`); negates `decision_function()` | Training-normal `(1 − prevalence)` quantile threshold (`0.00041`) |
| 4 | **Autoencoder (PyTorch)** | [`algorithms/04_autoencoder.py`](algorithms/04_autoencoder.py) | Unsupervised (`Class = 0` only; `10,000` rows in saved run) | Symmetric MLP (`30→64→16→64→30`, ReLU), Adam (`lr=1e-3`, `weight_decay=1e-5`), `20` epochs, batch `1024`; MSE anomaly score | Training-normal `(1 − prevalence)` quantile threshold (`9.39534`) |
| 5 | **Gaussian Mixture Model (GMM)** | [`algorithms/05_gaussian_mixture_model.py`](algorithms/05_gaussian_mixture_model.py) | Unsupervised (`Class = 0` only; `10,000` rows in saved run) | 5-component diagonal-covariance mixture (`reg_covar=1e-5`, `max_iter=200`); negated log-likelihood score | Training-normal `(1 − prevalence)` quantile threshold (`102.88752`) |
| 6 | **LightGBM** | [`algorithms/06_lightgbm.py`](algorithms/06_lightgbm.py) | Supervised (`100,000` rows, all `394` fraud, `class_weight="balanced"`) | Leaf-wise gradient boosting (`n_estimators=500`, `lr=0.05`, `num_leaves=31`, `seed=42`) | Fixed threshold `0.5` on `predict_proba[:, 1]` |
| 7 | **XGBoost** | [`algorithms/07_xgboost.py`](algorithms/07_xgboost.py) | Supervised (`100,000` rows, all `394` fraud, `scale_pos_weight=pos_weight`) | Regularized depth-wise GBDT (`n_estimators=500`, `max_depth=5`, `lr=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `eval_metric="aucpr"`) | Fixed threshold `0.5` on `predict_proba[:, 1]` |
| 8 | **CatBoost** | [`algorithms/08_catboost.py`](algorithms/08_catboost.py) | Supervised (`100,000` rows, all `394` fraud, `auto_class_weights="Balanced"`) | Oblivious (symmetric) decision trees (`iterations=500`, `depth=6`, `lr=0.05`, `random_seed=42`) | Fixed threshold `0.5` on `predict_proba[:, 1]` |
| 9 | **Random Forest** | [`algorithms/09_random_forest.py`](algorithms/09_random_forest.py) | Supervised (`100,000` rows, all `394` fraud, `class_weight="balanced_subsample"`) | Bagged tree ensemble (`n_estimators=400`, `min_samples_leaf=2`, `random_state=42`) | Fixed threshold `0.5` on `predict_proba[:, 1]` |
| 10 | **Logistic Regression** | [`algorithms/10_logistic_regression.py`](algorithms/10_logistic_regression.py) | Supervised (`100,000` rows, all `394` fraud, `class_weight="balanced"`) | Interpretable linear baseline (`solver="lbfgs"`, `max_iter=2000`, `random_state=42`) | Fixed threshold `0.5` on `predict_proba[:, 1]` |

---

## Model Evaluation

All ten models are scored on the identical **56,962-row held-out test set** (`56,864` legitimate, `98` fraud) using [`algorithms/utils.py`](algorithms/utils.py):

- **PR-AUC (Average Precision) — Primary Metric:** Summarizes precision across all recall thresholds and ignores true negatives. Critical under `0.1727%` fraud prevalence where accuracy (`99.83%` baseline) is uninformative and ROC-AUC can look overly optimistic.
- **Recall (Sensitivity):** `TP / (TP + FN)` — fraction of the `98` actual frauds caught. Emphasized because missed fraud (`FN`) carries direct financial loss.
- **Precision:** `TP / (TP + FP)` — fraction of alerts that are genuinely fraudulent, reflecting analyst investigation workload.
- **F1-score:** Harmonic mean of Precision and Recall at the model's reported operating threshold.
- **ROC-AUC:** Global true-positive vs. false-positive ranking ability across thresholds.
- **Confusion Matrix (`TN`, `FP`, `FN`, `TP`):** Exact classification counts alongside total generated alerts (`FP + TP`) and wall-clock runtime (`seconds`).

---

## Actual Experimental Results

All values below are read directly from [`results/model_comparison.csv`](results/model_comparison.csv) (sorted by `average_precision_PR_AUC` descending; execution log in [`results/run_log.txt`](results/run_log.txt), full analysis in [`docs/model_comparison.md`](docs/model_comparison.md)). All 10 algorithms completed with status `OK`.

| Rank | Algorithm | Type | PR-AUC | ROC-AUC | Precision | Recall | F1-score | Threshold | TN | FP | FN | TP | Alerts | Time (s) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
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

*Bold marks the best value in each metric column across all 10 models.*

### Best Model by Metric

| Metric | Best Overall Model | Score / Count | Best Unsupervised Model | Score / Count |
| --- | --- | ---: | --- | ---: |
| **PR-AUC (Average Precision)** | `lightgbm` | `0.88500` | `local_outlier_factor` | `0.42357` |
| **ROC-AUC** | `lightgbm` | `0.98278` | `gaussian_mixture_model` | `0.96501` |
| **Precision** | `random_forest` | `0.8696` | `gaussian_mixture_model` | `0.4126` |
| **Recall** | `logistic_regression` | `0.9184` (`90/98`) | `one_class_svm` | `0.9082` (`89/98`) |
| **F1-score** | `lightgbm` | `0.8442` | `gaussian_mixture_model` | `0.4896` |
| **Lowest False Positives (FP)** | `random_forest` | `12` | `gaussian_mixture_model` | `84` |
| **Lowest False Negatives (FN)** | `logistic_regression` | `8` | `one_class_svm` | `9` |
| **Fastest Runtime** | `logistic_regression` | `0.13 s` | `gaussian_mixture_model` | `0.21 s` |

### Supervised vs. Unsupervised Comparison

- **Large ranking gap in PR-AUC:** Supervised models span **`0.71691`–`0.88500`**, whereas unsupervised models span **`0.15535`–`0.42357`**. Even the strongest unsupervised ranker (`local_outlier_factor`, `0.42357`) scores less than half of `lightgbm` (`0.88500`).
- **ROC-AUC masks practical gaps:** All 10 algorithms cluster between `0.94887` and `0.98278` in ROC-AUC — a narrow `0.03391` spread despite a `0.72965` spread in PR-AUC and massive differences in false-positive counts (`12` vs. `4,514`).
- **Non-linear tree ensembles dominate balanced metrics:** `lightgbm`, `xgboost`, `random_forest`, and `catboost` all keep false positives `<= 40` and catch `80`–`86` of `98` frauds (`F1` `0.7679`–`0.8442`). By contrast, `logistic_regression` achieves high recall (`0.9184`) only by producing `1,421` false positives (`F1 = 0.1119`) at `threshold=0.5`.
- **Unsupervised threshold sensitivity:** `one_class_svm` captures `89/98` frauds (`0.9082` recall) but triggers `4,514` false positives (`0.0193` precision) because its in-sample quantile threshold (`0.00041`) sits near the RBF boundary. `gaussian_mixture_model` provides the cleanest unsupervised operating point (`P=0.4126`, `R=0.6020`, `F1=0.4896`, `84` FP).

---

## Visual Results

### 1. Precision–Recall Curves

![Precision-Recall Curves](results/precision_recall_curves.png)

Shows Precision versus Recall across all classification thresholds on the `56,962` test transactions.

- **Key observations:** The four supervised tree ensembles (`lightgbm`, `xgboost`, `random_forest`, `catboost`) stay near `precision ≈ 1.0` through recall `~0.65–0.75`, with `lightgbm` and `xgboost` leading in the high-recall region (`0.70–0.88`). `logistic_regression` shows an early dip before holding `~0.81–0.85` precision until recall `~0.80`, then drops sharply. Among unsupervised methods, `gaussian_mixture_model` peaks briefly near `0.88` at low recall (`~0.15`), while both `local_outlier_factor` and `gaussian_mixture_model` maintain `~0.40–0.58` precision through mid-recall, well ahead of `one_class_svm`, `autoencoder`, and `isolation_forest`.

### 2. ROC Curves

![ROC Curves](results/roc_curves.png)

Plots True Positive Rate (Recall) against False Positive Rate across thresholds relative to the random-guess diagonal.

- **Key observations:** All ten models climb steeply into the upper-left corner (`TPR > 0.80` at low `FPR`), producing high ROC-AUC scores (`0.94887`–`0.98278`). Compared with the Precision–Recall curves above, ROC curves visually compress the huge operational gap between supervised and unsupervised approaches under `0.1727%` fraud prevalence.

### 3. Confusion Matrices

![Confusion Matrices](results/confusion_matrices.png)

Displays the exact `TN`, `FP`, `FN`, and `TP` counts in a `5 × 2` grid at each model's reported operating threshold (`0.5` for supervised models; training-normal `(1 − prevalence)` quantile for unsupervised models).

- **Key observations:** `lightgbm` (`17` FP, `14` FN), `random_forest` (`12` FP, `18` FN), `xgboost` (`25` FP, `13` FN), and `catboost` (`40` FP, `12` FN) achieve low false-positive counts alongside high fraud capture. `logistic_regression` (`1,421` FP, `8` FN) and `one_class_svm` (`4,514` FP, `9` FN) demonstrate the severe alert-volume inflation caused by un-tuned thresholds. `isolation_forest` misses the most frauds (`69` FN, `29` TP).

---

## Repository Structure

Actual tracked layout of `CreditCardFraudDetection/`:

```text
CreditCardFraudDetection/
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
├── results/
│   ├── confusion_matrices.png
│   ├── model_comparison.csv
│   ├── precision_recall_curves.png
│   ├── roc_curves.png
│   ├── run_log.txt
│   └── predictions_<algorithm>.csv  (10 files, 56,962 rows each)
├── src/
│   └── run_all.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

*(Local runs also generate `catboost_info/`, which is excluded from version control by `.gitignore`.)*

---

## Installation and Execution

### 1. Clone and Install Dependencies (Windows PowerShell)

```powershell
git clone https://github.com/REMIEGIA/CreditCardFraudDetection.git
cd CreditCardFraudDetection
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Place the Dataset Locally (Do Not Commit)

Download `creditcard.csv` separately and place it either in the parent folder (`..\creditcard.csv`) or inside a gitignored path such as `data\creditcard.csv`. Because [`.gitignore`](.gitignore) excludes `creditcard.csv` and `data/`, it will not be tracked or uploaded to GitHub.

### 3. Run the Benchmark ([`src/run_all.py`](src/run_all.py))

```powershell
# Run all 10 algorithms using src/run_all.py CLI defaults
# (max-normal-train=50000, max-lof-train=20000, max-svm-train=10000, max-supervised-train=200000)
.\.venv\Scripts\python.exe .\src\run_all.py --data ..\creditcard.csv --output results_full

# Reproduce the exact saved results/ benchmark (writes to a separate folder to preserve results/)
.\.venv\Scripts\python.exe .\src\run_all.py --data ..\creditcard.csv --output results_rerun `
  --max-normal-train 10000 --max-lof-train 3000 --max-svm-train 2000 --max-supervised-train 100000
```

Each script in `algorithms/` can also be executed standalone (e.g., `.\.venv\Scripts\python.exe .\algorithms\06_lightgbm.py --data ..\creditcard.csv --output results_single`).

---

## Research Conclusion

### Key Findings
- **Data quality & anomaly geometry:** The dataset (`284,807 × 31`) has zero missing values, `1,081` exact duplicate rows (`19` fraud), heavy right skew in `Amount` (`16.98`), repeatable fraud spikes at Hour `02` (`1.7127%`), and extreme tail behavior in fraud cases (`96.95%` flagged by IQR across `12.66` features on average). Retaining outliers was essential to preserve fraud signal.
- **Effect of extreme class imbalance:** With `0.1727%` fraud (`577.88 : 1`), ROC-AUC (`0.94887`–`0.98278`) exaggerates model quality while PR-AUC (`0.15535`–`0.88500`) exposes true precision–recall separation.
- **Best-performing models:** **LightGBM** achieved the strongest overall performance (`PR-AUC=0.88500`, `ROC-AUC=0.98278`, `F1=0.8442`, `1.14 s`), closely followed by **XGBoost** (`PR-AUC=0.88161`, `F1=0.8173`). **Random Forest** achieved the highest precision (`0.8696`, `12` FP) at higher runtime (`18.82 s`). **Logistic Regression** led in recall (`0.9184`) and speed (`0.13 s`) but suffered severe precision loss (`0.0596`).
- **Unsupervised performance ceiling:** When labels are unavailable, **Local Outlier Factor** delivered the best ranking (`PR-AUC=0.42357`), while **Gaussian Mixture Model** offered the best operating-point balance (`ROC-AUC=0.96501`, `Precision=0.4126`, `F1=0.4896`).

### Limitations & Future Improvements
1. **Stratified vs. chronological split:** A random 80/20 stratified split does not measure forward-in-time generalization or concept drift; future runs should validate on a temporal split ordered by `Time`.
2. **Duplicate retention:** The `1,081` exact duplicate rows were kept in the baseline benchmark; deduplicating before splitting prevents train/test leakage.
3. **Un-tuned thresholds:** Default `0.5` thresholds hurt balanced `logistic_regression`, and in-sample quantiles hurt `one_class_svm`. Tuning thresholds on a dedicated validation fold (optimizing F1, Precision@K, or cost-weighted loss) would materially reduce false positives.
4. **Subsample caps:** The saved benchmark capped unsupervised training (`10,000` / `3,000` / `2,000`) and supervised training (`100,000`). Larger subsets, hyperparameter tuning, and early stopping remain clear next steps.
5. **Feature engineering:** Adding cyclical hour-of-day encodings, zero/micro-amount indicators, and cross-validation error tracking could strengthen both linear and non-linear detectors.

---

## References

1. **Dataset — European Credit Card Fraud Dataset (ULB Machine Learning Group):** Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium Series on Computational Intelligence (SSCI). Hosted on Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. **Algorithm Study Reference:** The repository [8wingflying/CreditCardAnomalyDetection](https://github.com/8wingflying/CreditCardAnomalyDetection/tree/main/algorithms) was referenced for studying anomaly-detection and classification algorithm approaches (see [`docs/reference.md`](docs/reference.md)). This project is an independent implementation and does not copy source code or claim to reproduce that repository's exact configurations or results.
3. **Libraries & Documentation:**
   - [scikit-learn](https://scikit-learn.org/stable/) (`IsolationForest`, `LocalOutlierFactor`, `OneClassSVM`, `GaussianMixture`, `RandomForestClassifier`, `LogisticRegression`, `StandardScaler`, metrics)
   - [PyTorch](https://pytorch.org/docs/stable/) (`nn.Module`, `DataLoader`, `Adam`, `MSELoss`)
   - [LightGBM](https://lightgbm.readthedocs.io/) (`LGBMClassifier`)
   - [XGBoost](https://xgboost.readthedocs.io/) (`XGBClassifier`)
   - [CatBoost](https://catboost.ai/docs/) (`CatBoostClassifier`)
   - [Pandas](https://pandas.pydata.org/docs/) and [NumPy](https://numpy.org/doc/)

---

## License

This project is licensed under the [MIT License](LICENSE).
