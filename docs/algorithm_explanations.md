# Algorithm Implementation Explanations

This document explains how each of the ten algorithms in `algorithms/` is implemented, trained, scored, and evaluated on the European credit card transaction dataset (`creditcard.csv`). Shared data loading, preprocessing, subsampling, scoring utilities, and evaluation metrics live in [`algorithms/utils.py`](../algorithms/utils.py).

## Shared Pipeline Context

- **Input features (30 total):** `Time`, PCA components `V1`–`V28`, and `Amount`.
- **Target:** `Class` (`0` = legitimate, `1` = fraud).
- **Split:** Stratified 80/20 split (`random_state=42`): 227,845 training rows (394 fraud; prevalence `0.001729`) and 56,962 held-out test rows (98 fraud; 56,864 legitimate).
- **Preprocessing (fitted on training data only):** `np.log1p` transform on `Amount` followed by `StandardScaler` across all 30 features, cast to `float32`.
- **Operating thresholds:**
  - *Unsupervised models (01–05):* threshold set to the `(1 - training_fraud_prevalence)` quantile of **training-normal** anomaly scores (`0.998271` quantile in this benchmark), avoiding test-label leakage.
  - *Supervised models (06–10):* fixed benchmark threshold `0.5` on predicted fraud probability.
- **Recorded run sample sizes:** In [`results/run_log.txt`](../results/run_log.txt), the saved benchmark logged `10,000` normal training rows (`--max-normal-train 10000`). Note that `run_log.txt` does not explicitly print the per-model sub-caps; reproducing the saved `results/model_comparison.csv` to 12 decimal places confirms the saved run used `--max-normal-train 10000 --max-lof-train 3000 --max-svm-train 2000 --max-supervised-train 100000` (whereas `src/run_all.py` defaults are `50000`, `20000`, `10000`, and `200000`).

---

## Unsupervised / Novelty Detection Algorithms (01–05)

### 01. Isolation Forest — `algorithms/01_isolation_forest.py`

- **Implementation process:** Wraps `sklearn.ensemble.IsolationForest` in `build_model()` and `run()`. Trains on `normal_train` (preprocessed legitimate transactions only) and negates `decision_function()` so higher scores indicate more anomalous transactions.
- **Application to dataset:** Receives the 30 standardized features (`Time`, `V1`–`V28`, `log1p(Amount)`) for legitimate training rows. In the saved run, all 10,000 normal rows were used.
- **Training procedure:** Fits 300 isolation trees in parallel (`n_jobs=-1`) without label information; scores both `normal_train` (for quantile calibration) and `Xte` (56,962 held-out rows).
- **Important parameters:** `n_estimators=300`, `max_samples="auto"`, `contamination="auto"`, `random_state=42`, `n_jobs=-1`.
- **Evaluation approach:** Quantile threshold from `score_train` (`0.14667` in the saved run), evaluated with PR-AUC, ROC-AUC, precision, recall, F1, and confusion matrix.
- **Observed strengths and limitations:** Strong global ranking (`ROC-AUC=0.95501`) and modest false-positive volume (`89` FP, `118` alerts) in `0.96s`, but the weakest PR-AUC (`0.15535`), recall (`0.2959`, only `29/98` frauds caught), and F1 (`0.2685`) of all ten models because random axis-aligned partitions on 10,000 normal rows struggled to separate high-precision fraud clusters from normal tails.

### 02. Local Outlier Factor (LOF) — `algorithms/02_local_outlier_factor.py`

- **Implementation process:** Uses `sklearn.neighbors.LocalOutlierFactor` with `novelty=True` so the fitted model can score unseen test rows via `score_samples()`. Scores are negated (`-model.score_samples(...)`) so lower local density yields higher anomaly scores.
- **Application to dataset:** Subsamples `normal_train` up to `max_samples` (CLI default `20,000`) via `sample_rows()`. The saved benchmark results match `--max-lof-train 3000` (`3,000` normal rows).
- **Training procedure:** Builds a neighborhood index over the standardized 30-dimensional normal subset, then queries 35 nearest neighbors for both `lof_train` (threshold calibration) and `Xte`.
- **Important parameters:** `n_neighbors=35`, `novelty=True`, `contamination="auto"`, `n_jobs=-1`.
- **Evaluation approach:** Training-normal quantile threshold (`3.10884` in the saved run) evaluated on the held-out test set.
- **Observed strengths and limitations:** Best unsupervised PR-AUC (`0.42357`) and highest unsupervised recall among reasonable-precision models (`0.6633`, `65/98` frauds detected) in just `0.24s`. However, it generated `134` false positives (`P=0.3266`, `F1=0.4377`) and had the lowest ROC-AUC overall (`0.94887`), reflecting sensitivity to local density variations and the high computational cost of scaling `n_neighbors` queries to much larger training sets.

### 03. One-Class SVM — `algorithms/03_one_class_svm.py`

- **Implementation process:** Fits `sklearn.svm.OneClassSVM` with an RBF kernel on a capped legitimate training sample and negates `decision_function(...).ravel()` so points outside the learned boundary produce higher anomaly scores.
- **Application to dataset:** Uses `sample_rows()` capped at `max_samples` (CLI default `10,000`) due to the quadratic-to-cubic complexity of RBF kernel optimization. The saved benchmark results match `--max-svm-train 2000` (`2,000` normal rows).
- **Training procedure:** Sets `nu=max(prevalence, 0.001)` (`0.001729` in the saved run) and fits with a 2,000 MB kernel cache (`cache_size=2000`), then evaluates signed boundary distances on `svm_train` and `Xte`.
- **Important parameters:** `kernel="rbf"`, `gamma="scale"`, `nu=max(prevalence, 0.001)`, `cache_size=2000`, `max_samples=10000`.
- **Evaluation approach:** Training-normal quantile threshold (`0.00041` in the saved run) evaluated against the 56,962 test transactions.
- **Observed strengths and limitations:** Achieves very high recall (`0.9082`, `89/98` frauds caught) and strong ROC-AUC (`0.95814`) in `0.49s` at the `2,000`-row sample cap. Its major limitation in this run is severe over-alerting: `4,603` alerts (`4,514` false positives), collapsing precision to `0.0193` and F1 to `0.0379` — making the threshold unusable operationally without recalibration, because the quantile computed on in-sample support-vector scores sits very close to `0` where unseen normal rows frequently fall outside the tight RBF boundary.

### 04. Autoencoder (PyTorch) — `algorithms/04_autoencoder.py`

- **Implementation process:** Defines a symmetric fully-connected MLP (`30 -> 64 -> 16 -> 64 -> 30` with ReLU activations) in PyTorch (`nn.Module`). PyTorch is imported optionally so the runner logs `SKIPPED` if unavailable.
- **Application to dataset:** Trains strictly on standardized legitimate transactions (`normal_train`), compressing 30 features into a 16-unit bottleneck and reconstructing them. Anomaly scores are per-row MSE values computed in batches of 8,192 via `compute_reconstruction_error()`.
- **Training procedure:** Deterministic seed (`torch.manual_seed(42)`), auto-selected CUDA/CPU device, `TensorDataset` + `DataLoader(batch_size=1024, shuffle=True)`, trained for 20 epochs with Adam (`lr=1e-3`, `weight_decay=1e-5`) and `nn.MSELoss()`.
- **Important parameters:** Architecture `d-64-16-64-d`, `ReLU`, `epochs=20`, `batch_size=1024`, `lr=1e-3`, `weight_decay=1e-5`, inference `batch_size=8192`.
- **Evaluation approach:** Training-normal MSE quantile threshold (`9.39534` in the saved run), producing PR-AUC, ROC-AUC, precision, recall, F1, and confusion matrix.
- **Observed strengths and limitations:** Moderate runtime (`1.64s`) and solid ROC-AUC (`0.95496`) with controlled alert volume (`172` alerts, `126` FP). However, with only 10,000 normal rows and 20 epochs of un-tuned capacity, it ranked second-weakest in PR-AUC (`0.26133`) and missed more than half of fraud cases (`52` FN, `R=0.4694`, `F1=0.3407`).

### 05. Gaussian Mixture Model (GMM) — `algorithms/05_gaussian_mixture_model.py`

- **Implementation process:** Uses `sklearn.mixture.GaussianMixture` with diagonal covariance matrices for numerical stability in 30 dimensions. Negates `score_samples()` (log-likelihood) so low-probability transactions receive higher anomaly scores.
- **Application to dataset:** Calls `sample_rows()` capped at `max_samples` (default `50,000`; `10,000` in the saved run) and fits 5 Gaussian components to the legitimate standardized features.
- **Training procedure:** Expectation-Maximization for up to `max_iter=200` iterations with covariance regularization `reg_covar=1e-5` and `random_state=42`.
- **Important parameters:** `n_components=5`, `covariance_type="diag"`, `reg_covar=1e-5`, `max_iter=200`, `random_state=42`.
- **Evaluation approach:** Training-normal negative log-likelihood quantile threshold (`102.88752` in the saved run) evaluated on the held-out test set.
- **Observed strengths and limitations:** Best unsupervised **ROC-AUC** (`0.96501`), **precision** (`0.4126`), **F1** (`0.4896`), and lowest unsupervised false positives (`84` FP, `143` alerts) while being the fastest unsupervised model (`0.21s`). Trade-offs: slightly lower PR-AUC (`0.41162`) and recall (`0.6020`, `39` FN) than LOF, and the diagonal-covariance assumption ignores correlations between raw `Time`, `Amount`, and PCA components.

---

## Supervised Classification Algorithms (06–10)

All supervised models consume `Xfit, yfit` prepared by `prepare_supervised_training_data()`, which keeps **all** fraud cases (`394`) and caps negatives if total training rows exceed `max_train`. Predicted probabilities (`predict_proba(Xte)[:, 1]`) are evaluated at the fixed threshold `0.5`.

### 06. LightGBM — `algorithms/06_lightgbm.py`

- **Implementation process:** Optional import wrapper around `lightgbm.LGBMClassifier`, using `score_supervised_model()` and `evaluate_supervised()`.
- **Application to dataset:** Trains directly on the 30 standardized features with `class_weight="balanced"` to amplify the 394 positive fraud examples against the much larger legitimate class.
- **Training procedure:** Leaf-wise gradient boosting with 500 trees across all CPU cores (`n_jobs=-1`), silent verbosity (`verbosity=-1`), and fixed seed `42`.
- **Important parameters:** `n_estimators=500`, `learning_rate=0.05`, `num_leaves=31`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1`, `verbosity=-1`.
- **Evaluation approach:** Fixed threshold `0.5` on `predict_proba[:, 1]`.
- **Observed strengths and limitations:** Strongest overall model in the benchmark: #1 in **PR-AUC** (`0.88500`), **ROC-AUC** (`0.98278`), and **F1** (`0.8442`), with only `17` false positives and `14` false negatives (`101` alerts) in `1.14s`. Still misses 14 frauds at `threshold=0.5`, and relies on balanced reweighting without validation-based early stopping or threshold tuning.

### 07. XGBoost — `algorithms/07_xgboost.py`

- **Implementation process:** Optional import wrapper around `xgboost.XGBClassifier`, dynamically receiving `pos_weight` (`neg_count / pos_count`) from `prepare_supervised_training_data()` (or computing it internally if run standalone).
- **Application to dataset:** Uses depth-wise regularized boosted trees on the 30 standardized features with `eval_metric="aucpr"` to align objective tracking with class imbalance.
- **Training procedure:** Fits 500 trees with stochastic row and column subsampling (`0.8`) and L2 leaf regularization (`reg_lambda=1.0`).
- **Important parameters:** `n_estimators=500`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, `scale_pos_weight=pos_weight`, `eval_metric="aucpr"`, `random_state=42`, `n_jobs=-1`.
- **Evaluation approach:** Fixed threshold `0.5` on `predict_proba[:, 1]`.
- **Observed strengths and limitations:** Very close second overall: `PR-AUC=0.88161` (-`0.00339` vs LightGBM), `ROC-AUC=0.98190`, `R=0.8673` (`85/98` frauds caught), `F1=0.8173`, `1.50s` runtime. Slightly lower precision (`0.7727`, `25` FP) than LightGBM and Random Forest at `0.5`.

### 08. CatBoost — `algorithms/08_catboost.py`

- **Implementation process:** Optional import wrapper around `catboost.CatBoostClassifier` with `auto_class_weights="Balanced"`.
- **Application to dataset:** Applies symmetric (oblivious) decision trees of depth 6 to the 30 preprocessed numeric features.
- **Training procedure:** Runs 500 boosting iterations across all threads (`thread_count=-1`) with `verbose=False` and `random_seed=42`. Note that CatBoost writes auxiliary log artifacts to `catboost_info/` by default (ignored via `.gitignore`).
- **Important parameters:** `iterations=500`, `depth=6`, `learning_rate=0.05`, `auto_class_weights="Balanced"`, `verbose=False`, `random_seed=42`, `thread_count=-1`.
- **Evaluation approach:** Fixed threshold `0.5` on `predict_proba[:, 1]`.
- **Observed strengths and limitations:** Strong ranking (`ROC-AUC=0.97559`, #3 overall) and strong recall among tree ensembles (`R=0.8776`, `86/98` frauds caught) in `3.83s`. Its `PR-AUC` (`0.85582`) virtually ties Random Forest, but lower precision (`0.6825`, `40` FP) pulls F1 down to `0.7679` at the fixed `0.5` threshold.

### 09. Random Forest — `algorithms/09_random_forest.py`

- **Implementation process:** Uses `sklearn.ensemble.RandomForestClassifier` with per-bootstrap class weighting (`balanced_subsample`).
- **Application to dataset:** Trains 400 parallel decision trees on standardized features; each tree averages class probabilities over leaf samples of at least 2 observations.
- **Training procedure:** Fits bagged randomized trees across all CPU cores (`n_jobs=-1`) with `random_state=42`.
- **Important parameters:** `n_estimators=400`, `min_samples_leaf=2`, `class_weight="balanced_subsample"`, `random_state=42`, `n_jobs=-1`.
- **Evaluation approach:** Fixed threshold `0.5` on averaged `predict_proba[:, 1]`.
- **Observed strengths and limitations:** Best **precision** (`0.8696`, only `12` false positives, `92` total alerts) and #2 **F1** (`0.8421`, just `0.0021` behind LightGBM) across all ten models, with #3 **PR-AUC** (`0.85635`). Limitations: slowest training time in the benchmark (`18.82s`, ~16× slower than LightGBM), lower recall (`0.8163`, `18` missed frauds), and lowest ROC-AUC among the supervised classifiers (`0.96774`).

### 10. Logistic Regression — `algorithms/10_logistic_regression.py`

- **Implementation process:** Uses `sklearn.linear_model.LogisticRegression` with the `lbfgs` optimizer and `class_weight="balanced"`.
- **Application to dataset:** Fits a single global linear hyperplane over the 30 standardized features (`log1p(Amount)` and `StandardScaler` are essential for well-conditioned LBFGS convergence).
- **Training procedure:** Optimizes balanced cross-entropy loss with up to `max_iter=2000` iterations and `random_state=42`.
- **Important parameters:** `max_iter=2000`, `class_weight="balanced"`, `solver="lbfgs"`, `random_state=42`.
- **Evaluation approach:** Fixed threshold `0.5` on `predict_proba[:, 1]`.
- **Observed strengths and limitations:** Fastest model overall (`0.13s`), highest **recall** of all ten models (`0.9184`, `90/98` frauds caught, only `8` FN), and competitive ROC-AUC (`0.97117`). However, balanced class weighting shifts predicted log-odds heavily upward, so evaluating at `threshold=0.5` produces `1,511` alerts (`1,421` FP), resulting in severe precision collapse (`0.0596`) and poor F1 (`0.1119`), along with a substantially lower PR-AUC (`0.71691`) than tree ensembles because a linear boundary cannot capture non-linear fraud interactions.
