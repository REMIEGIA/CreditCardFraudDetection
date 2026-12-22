# Credit Card Fraud Detection with 10 Machine Learning Algorithms

A reproducible research project for comparing ten algorithms on the European credit-card transaction dataset.

## Algorithms

1. Isolation Forest
2. Local Outlier Factor (LOF)
3. One-Class SVM
4. Autoencoder (PyTorch)
5. Gaussian Mixture Model (GMM)
6. LightGBM
7. XGBoost
8. CatBoost
9. Random Forest
10. Logistic Regression

This project is an independent implementation informed by the algorithm-guide structure in
[8wingflying/CreditCardAnomalyDetection](https://github.com/8wingflying/CreditCardAnomalyDetection/tree/main/algorithms).
It does not copy that repository's source files. Check each guide and cite it appropriately in
your own academic report.

## Dataset

Expected CSV columns: `Time`, `V1` ... `V28`, `Amount`, `Class`.
Place the dataset at `D:\G140A001\creditcard.csv` or provide another path with `--data`.
**Do not commit `creditcard.csv` to GitHub.** It may contain sensitive or licensed data and is not
needed for sharing the code.

## Setup (Windows PowerShell)

```powershell
cd D:\G140A001
# Extract this project ZIP here, so the folder is D:\G140A001\CreditCardFraudDetection-ML

cd .\CreditCardFraudDetection-ML
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch installation can vary by machine. If the default `torch` install fails, use the official
PyTorch selector at https://pytorch.org/get-started/locally/ and install the CPU build.

## Run all 10 algorithms

```powershell
python .\src\run_all.py --data ..\creditcard.csv
```

For a faster smoke test:

```powershell
python .\src\run_all.py --data ..\creditcard.csv --max-normal-train 10000 --max-supervised-train 100000
```

Results are written to `results/`:
- `model_comparison.csv`
- `predictions_<algorithm>.csv`
- `precision_recall_curves.png`
- `roc_curves.png`
- `confusion_matrices.png`
- `run_log.txt`

Algorithms whose optional package is not installed are marked `SKIPPED` in the log; install the
package and rerun to include them.

## Evaluation design

- A stratified train/test split is used to make a stable first benchmark with this highly imbalanced
  dataset. The split is reproducible (`random_state=42`).
- Preprocessing is fitted on training data only.
- Supervised models train with labels and class-imbalance handling where supported.
- Unsupervised / novelty-detection models are fitted only on legitimate (`Class=0`) training rows.
- Unsupervised anomaly thresholds are calibrated from the training-normal score distribution using
  the observed training fraud prevalence as a benchmark alert rate. The test labels are not used to
  fit the anomaly models or their thresholds.
- PR-AUC (Average Precision) is emphasized because fraud is rare. ROC-AUC, precision, recall, F1,
  and confusion matrices are also reported.
- LOF and One-Class SVM are computationally expensive. The script caps their normal training
  sample size; adjust `--max-normal-train` only after checking runtime and memory.

**Research limitation:** A stratified split is useful for a first reproducible comparison but does
not test future-time generalization. A later experiment should use a chronological split based on
`Time`, with preprocessing fitted on the earlier period only.

## Important interpretation

An anomaly is not automatically fraud. A high anomaly score is a review signal. Compare models
using PR-AUC, recall at an acceptable precision, false-positive workload, and domain constraints;
do not select a model using accuracy alone.

## Project structure

```text
CreditCardFraudDetection-ML/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── docs/
│   ├── methodology.md
│   └── reference.md
├── src/
│   └── run_all.py
└── results/
    └── .gitkeep
```
