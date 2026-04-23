"""Train a Random Forest baseline plus optional comparison models.

Covers the bonus requirements:
 * Hyperparameter tuning    -- RandomizedSearchCV over RF
 * Class imbalance handling -- class_weight='balanced' on RF and LogReg
 * Multiple-model comparison -- RF, Logistic Regression, and LightGBM

Artifacts written:
 * results/rf_baseline.joblib        (ignored by git)
 * results/best_model.joblib         (ignored by git)
 * results/training_summary.json
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

import joblib
import numpy as np
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

from .data import Dataset, load_dataset
from .utils import RANDOM_STATE, RESULTS_DIR, ensure_dirs, get_logger, set_seed

log = get_logger(__name__)


def build_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def build_logreg() -> Pipeline:
    # EMBER features are dense with magnitudes spanning many orders.
    # Centering + scaling is required for lbfgs to converge in reasonable time;
    # liblinear on these features stalls for 15+ minutes before finishing.
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            solver="lbfgs",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ])


def build_lgbm() -> "LGBMClassifier":
    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=64,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=-1,
    )


def tune_rf(X: np.ndarray, y: np.ndarray, n_iter: int = 8) -> RandomizedSearchCV:
    base = RandomForestClassifier(
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    param_dist = {
        "n_estimators": randint(150, 400),
        "max_depth": [None, 12, 20, 32],
        "min_samples_leaf": randint(1, 8),
        "max_features": ["sqrt", "log2", 0.3],
    }
    search = RandomizedSearchCV(
        base,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="f1",
        cv=3,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=0,
    )
    log.info("running RandomizedSearchCV over RF (%d iters, 3-fold)", n_iter)
    search.fit(X, y)
    log.info("best RF params: %s", search.best_params_)
    log.info("best CV f1: %.4f", search.best_score_)
    return search


def train_all(ds: Dataset, skip_tuning: bool) -> dict[str, Any]:
    models: dict[str, Any] = {}
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    rf = build_rf().fit(ds.X_train, ds.y_train)
    timings["rf_baseline"] = time.perf_counter() - t0
    models["rf_baseline"] = rf
    log.info("RF baseline trained in %.1fs", timings["rf_baseline"])

    t0 = time.perf_counter()
    logreg = build_logreg().fit(ds.X_train, ds.y_train)
    timings["logreg"] = time.perf_counter() - t0
    models["logreg"] = logreg
    log.info("Logistic Regression trained in %.1fs", timings["logreg"])

    if HAS_LGBM:
        t0 = time.perf_counter()
        lgbm = build_lgbm().fit(ds.X_train, ds.y_train)
        timings["lightgbm"] = time.perf_counter() - t0
        models["lightgbm"] = lgbm
        log.info("LightGBM trained in %.1fs", timings["lightgbm"])
    else:
        log.warning("lightgbm not installed, skipping LightGBM comparison")

    if skip_tuning:
        best_name, best_model = "rf_baseline", rf
    else:
        t0 = time.perf_counter()
        search = tune_rf(ds.X_train, ds.y_train)
        timings["rf_tuned_search"] = time.perf_counter() - t0
        best_rf = search.best_estimator_
        models["rf_tuned"] = best_rf
        models["_rf_search_best_params"] = search.best_params_
        models["_rf_search_best_cv_f1"] = float(search.best_score_)
        best_name, best_model = "rf_tuned", best_rf

    return {
        "models": models,
        "timings": timings,
        "best_name": best_name,
        "best_model": best_model,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline + comparison models on EMBER.")
    parser.add_argument("--subsample-train", type=int, default=100_000,
                        help="Max labeled training rows to load. 0 means all.")
    parser.add_argument("--subsample-test", type=int, default=25_000,
                        help="Max test rows to load. 0 means all.")
    parser.add_argument("--skip-tuning", action="store_true",
                        help="Skip the RandomizedSearchCV tuning step.")
    parser.add_argument("--force-synthetic", action="store_true",
                        help="Force the synthetic fallback even if EMBER is present.")
    args = parser.parse_args()

    ensure_dirs()
    set_seed()

    ds = load_dataset(
        subsample_train=args.subsample_train or None,
        subsample_test=args.subsample_test or None,
        force_synthetic=args.force_synthetic,
    )

    out = train_all(ds, skip_tuning=args.skip_tuning)
    models = out["models"]

    for name in ("rf_baseline", "logreg", "lightgbm", "rf_tuned"):
        if name in models:
            joblib.dump(models[name], RESULTS_DIR / f"{name}.joblib")
    joblib.dump(out["best_model"], RESULTS_DIR / "best_model.joblib")
    log.info("saved trained models to %s", RESULTS_DIR)

    summary = {
        "data_source": ds.source,
        "n_train": int(ds.X_train.shape[0]),
        "n_test": int(ds.X_test.shape[0]),
        "n_features": int(ds.n_features),
        "train_pos_rate": float(np.mean(ds.y_train)),
        "test_pos_rate": float(np.mean(ds.y_test)),
        "models_trained": [k for k in models if not k.startswith("_")],
        "best_model": out["best_name"],
        "timings_seconds": {k: round(v, 2) for k, v in out["timings"].items()},
        "rf_search_best_params": models.get("_rf_search_best_params"),
        "rf_search_best_cv_f1": models.get("_rf_search_best_cv_f1"),
    }
    with open(RESULTS_DIR / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log.info("training summary -> %s", RESULTS_DIR / "training_summary.json")


if __name__ == "__main__":
    main()
