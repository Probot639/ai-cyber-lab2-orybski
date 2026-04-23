"""Evaluate trained models against the EMBER test split.

Outputs:
 * results/metrics.json         -- top-level keys are accuracy/precision/recall/f1
                                   for the best model, plus a per_model block
                                   with full comparison numbers.
 * results/confusion_matrix.png -- confusion matrix for the best model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .data import load_dataset
from .utils import RESULTS_DIR, ensure_dirs, get_logger, set_seed

log = get_logger(__name__)


def evaluate(model, X, y) -> dict[str, float]:
    y_pred = model.predict(X)
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
    }
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)[:, 1]
            metrics["roc_auc"] = roc_auc_score(y, proba)
        except (ValueError, IndexError):
            pass
    return {k: float(v) for k, v in metrics.items()}


def plot_confusion(cm: np.ndarray, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["benign", "malicious"],
        yticklabels=["benign", "malicious"],
        ax=ax,
    )
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsample-train", type=int, default=100_000)
    parser.add_argument("--subsample-test", type=int, default=25_000)
    parser.add_argument("--force-synthetic", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    set_seed()

    ds = load_dataset(
        subsample_train=args.subsample_train or None,
        subsample_test=args.subsample_test or None,
        force_synthetic=args.force_synthetic,
    )

    per_model: dict[str, dict[str, float]] = {}
    for name in ("rf_baseline", "logreg", "lightgbm", "rf_tuned"):
        path = RESULTS_DIR / f"{name}.joblib"
        if path.exists():
            model = joblib.load(path)
            per_model[name] = evaluate(model, ds.X_test, ds.y_test)

    best_path = RESULTS_DIR / "best_model.joblib"
    if not best_path.exists():
        raise FileNotFoundError(
            f"{best_path} not found. Run `python -m src.train` first."
        )
    best_model = joblib.load(best_path)

    summary_path = RESULTS_DIR / "training_summary.json"
    best_name = "best_model"
    if summary_path.exists():
        with open(summary_path) as f:
            tsum = json.load(f)
        best_name = tsum.get("best_model", "best_model")

    best_metrics = per_model.get(best_name) or evaluate(best_model, ds.X_test, ds.y_test)

    for label, metrics in per_model.items():
        log.info(
            "%s: acc=%.4f prec=%.4f rec=%.4f f1=%.4f",
            label,
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
        )

    cm = confusion_matrix(ds.y_test, best_model.predict(ds.X_test))
    plot_path = RESULTS_DIR / "confusion_matrix.png"
    plot_confusion(cm, plot_path, title=f"Confusion matrix - {best_name}")
    log.info("confusion matrix -> %s", plot_path)

    metrics_payload: dict[str, Any] = {
        **best_metrics,
        "best_model": best_name,
        "data_source": ds.source,
        "n_test": int(ds.X_test.shape[0]),
        "confusion_matrix": cm.tolist(),
        "per_model": per_model,
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_payload, f, indent=2)
    log.info("metrics -> %s", RESULTS_DIR / "metrics.json")


if __name__ == "__main__":
    main()
