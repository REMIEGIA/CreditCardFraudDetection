"""Main benchmark runner that imports and executes all ten algorithm modules."""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
import warnings
from pathlib import Path

import pandas as pd

# Ensure repository root is importable when executed as `python src/run_all.py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms import SUPERVISED_MODULES, UNSUPERVISED_MODULES
from algorithms.utils import (
    SEED,
    plot_confusion_matrices,
    plot_curves,
    prepare_normal_training_data,
    prepare_supervised_training_data,
    setup_logging,
    split_and_preprocess,
)


def load_algorithm_module(module_name: str):
    """Dynamically import a numbered module from the ``algorithms`` package."""
    return importlib.import_module(f"algorithms.{module_name}")


def run_unsupervised_suite(
    Xtr,
    Xte,
    ytr,
    yte,
    out_dir: Path,
    max_normal: int,
    max_lof: int,
    max_svm: int,
):
    """Execute the five unsupervised/novelty algorithm modules sequentially."""
    rows, curves = [], []
    # Keep a single shared RNG stream across unsupervised modules for exact reproducibility.
    normal, prevalence, rng = prepare_normal_training_data(
        Xtr, ytr, max_normal=max_normal, seed=SEED
    )

    sample_caps = {
        "02_local_outlier_factor": max_lof,
        "03_one_class_svm": max_svm,
        "05_gaussian_mixture_model": max_normal,
    }

    for mod_name in UNSUPERVISED_MODULES:
        module = load_algorithm_module(mod_name)
        kwargs = {
            "normal_train": normal,
            "Xte": Xte,
            "yte": yte,
            "prevalence": prevalence,
            "out_dir": out_dir,
            "rng": rng,
            "seed": SEED,
        }
        if mod_name in sample_caps:
            kwargs["max_samples"] = sample_caps[mod_name]

        result = module.run(**kwargs)
        if result is not None:
            row, curve = result
            rows.append(row)
            curves.append(curve)

    return rows, curves


def run_supervised_suite(Xtr, Xte, ytr, yte, out_dir: Path, max_train: int):
    """Execute the five supervised algorithm modules sequentially."""
    rows, curves = [], []
    Xfit, yfit, pos_weight = prepare_supervised_training_data(
        Xtr, ytr, max_train=max_train, seed=SEED
    )

    for mod_name in SUPERVISED_MODULES:
        module = load_algorithm_module(mod_name)
        result = module.run(
            Xfit=Xfit,
            yfit=yfit,
            Xte=Xte,
            yte=yte,
            out_dir=out_dir,
            pos_weight=pos_weight,
            seed=SEED,
            threshold=0.5,
        )
        if result is not None:
            row, curve = result
            rows.append(row)
            curves.append(curve)

    return rows, curves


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

    Xtr, Xte, ytr, yte, _ = split_and_preprocess(
        Path(args.data), test_size=args.test_size, seed=SEED
    )

    unsup_rows, unsup_curves = run_unsupervised_suite(
        Xtr, Xte, ytr, yte, out_dir,
        args.max_normal_train, args.max_lof_train, args.max_svm_train,
    )
    sup_rows, sup_curves = run_supervised_suite(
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
