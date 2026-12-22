# Methodology and execution process

## 1. Input validation
The runner checks that the CSV contains `Time`, `Amount`, `Class`, and all 28 PCA features
(`V1`–`V28`), that `Class` contains only 0 and 1, and that values are finite.

## 2. Train/test separation
A reproducible stratified 80/20 split is used for the initial comparison. The split occurs before
scaling, transformation, feature engineering, or model fitting. This preserves a representative
fraud proportion in both partitions. It is not a substitute for a future-time test.

## 3. Shared features
The model features are `Time`, `V1`–`V28`, and `Amount`. `Amount` is transformed with `log1p`
after validating nonnegative values. The scaler is fitted on training data only. The raw
`Time` field is retained in this baseline; cyclical hour features can be evaluated as a separate
ablation because the dataset spans approximately two days.

## 4. Unsupervised / novelty methods
Isolation Forest, LOF, One-Class SVM, Autoencoder, and GMM are trained only on legitimate
training observations. They produce continuous anomaly scores for the held-out test set.
Their alert threshold is derived from the training-normal score quantile corresponding to the
training fraud prevalence. This avoids choosing the threshold from test labels.

## 5. Supervised methods
LightGBM, XGBoost, CatBoost, Random Forest, and Logistic Regression are trained on the labeled
training partition. Class weights / positive-class weights are used where available. No SMOTE is
applied in this baseline.

## 6. Metrics
Average Precision (PR-AUC) is the primary ranking metric. ROC-AUC, precision, recall, F1, and
confusion-matrix counts are reported at the model's chosen operating threshold. Accuracy is not
used as the primary selection metric because the class distribution is extremely imbalanced.

## 7. Reproducibility
All random seeds are set to 42. Training caps for expensive unsupervised methods are configurable.
The runner records execution time and writes all outputs under `results/`.
