"""Credit card fraud detection algorithm modules.

Each numbered module implements one of the ten benchmarked algorithms and
exposes a consistent ``run(...)`` interface plus a standalone CLI entry point.
"""

ALGORITHM_MODULES = [
    "01_isolation_forest",
    "02_local_outlier_factor",
    "03_one_class_svm",
    "04_autoencoder",
    "05_gaussian_mixture_model",
    "06_lightgbm",
    "07_xgboost",
    "08_catboost",
    "09_random_forest",
    "10_logistic_regression",
]

UNSUPERVISED_MODULES = ALGORITHM_MODULES[:5]
SUPERVISED_MODULES = ALGORITHM_MODULES[5:]
