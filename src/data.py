"""Dataset loading for the EMBER2018 malware feature set.

Two paths are supported:

1. Real EMBER2018 vectorized files in ``data/raw/ember2018/``:
   ``X_train.dat``, ``y_train.dat``, ``X_test.dat``, ``y_test.dat``.
   These are numpy memmap files released by Elastic/Endgame at
   https://github.com/elastic/ember.

2. A synthetic EMBER-shaped fallback generated with
   ``sklearn.datasets.make_classification``. This lets the pipeline run
   end-to-end on a fresh clone without the 10 GB download. Metrics from
   this path are not meaningful as malware results and the loader logs a
   clear warning when used.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from .utils import (
    EMBER_DIR,
    EMBER_FEATURE_DIM,
    RANDOM_STATE,
    get_logger,
)

log = get_logger(__name__)


@dataclass
class Dataset:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    source: str  # "ember" or "synthetic"

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]


def _ember_files_present(path: Path) -> bool:
    required = ["X_train.dat", "y_train.dat", "X_test.dat", "y_test.dat"]
    return all((path / name).exists() for name in required)


def _infer_rows(path: Path, n_features: int) -> int:
    """Infer row count from file size, assuming float32."""
    return path.stat().st_size // (n_features * 4)


def _load_ember(
    path: Path,
    subsample_train: Optional[int],
    subsample_test: Optional[int],
    seed: int,
) -> Dataset:
    """Load vectorized EMBER2018 files using numpy memmap.

    Row counts are inferred from file size because the official vectorizer
    may or may not include the 100k unlabeled train rows depending on how
    it was invoked. Unlabeled samples (label -1) are dropped from training.
    """
    log.info("loading EMBER2018 from %s", path)
    n_train_rows = _infer_rows(path / "X_train.dat", EMBER_FEATURE_DIM)
    n_test_rows = _infer_rows(path / "X_test.dat", EMBER_FEATURE_DIM)
    log.info("inferred rows: train=%d, test=%d", n_train_rows, n_test_rows)

    X_train = np.memmap(
        path / "X_train.dat",
        dtype=np.float32,
        mode="r",
        shape=(n_train_rows, EMBER_FEATURE_DIM),
    )
    y_train = np.memmap(
        path / "y_train.dat", dtype=np.float32, mode="r", shape=(n_train_rows,)
    )
    X_test = np.memmap(
        path / "X_test.dat",
        dtype=np.float32,
        mode="r",
        shape=(n_test_rows, EMBER_FEATURE_DIM),
    )
    y_test = np.memmap(
        path / "y_test.dat", dtype=np.float32, mode="r", shape=(n_test_rows,)
    )

    labeled = np.where(y_train != -1)[0]
    log.info("train: %d labeled of %d total", len(labeled), len(y_train))

    rng = np.random.default_rng(seed)
    if subsample_train is not None and subsample_train < len(labeled):
        idx = rng.choice(labeled, size=subsample_train, replace=False)
        idx.sort()
    else:
        idx = labeled

    X_tr = np.asarray(X_train[idx], dtype=np.float32)
    y_tr = np.asarray(y_train[idx], dtype=np.int8)

    if subsample_test is not None and subsample_test < len(y_test):
        tidx = rng.choice(len(y_test), size=subsample_test, replace=False)
        tidx.sort()
        X_te = np.asarray(X_test[tidx], dtype=np.float32)
        y_te = np.asarray(y_test[tidx], dtype=np.int8)
    else:
        X_te = np.asarray(X_test, dtype=np.float32)
        y_te = np.asarray(y_test, dtype=np.int8)

    return Dataset(X_tr, X_te, y_tr, y_te, source="ember")


def _load_synthetic(
    n_train: int,
    n_test: int,
    seed: int,
) -> Dataset:
    log.warning(
        "EMBER files not found at %s; generating synthetic EMBER-shaped data. "
        "Results will not reflect real malware classification performance.",
        EMBER_DIR,
    )
    n_total = n_train + n_test
    X, y = make_classification(
        n_samples=n_total,
        n_features=EMBER_FEATURE_DIM,
        n_informative=80,
        n_redundant=40,
        n_repeated=0,
        n_clusters_per_class=3,
        weights=[0.5, 0.5],
        flip_y=0.03,
        class_sep=1.1,
        random_state=seed,
    )
    # EMBER features are sparse and heavy-tailed. Approximate that shape by
    # zeroing a random 60% of entries and exponentiating the rest.
    rng = np.random.default_rng(seed)
    mask = rng.random(X.shape) < 0.6
    X = X.astype(np.float32)
    X[mask] = 0.0
    X = np.sign(X) * np.log1p(np.abs(X))

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=n_test, random_state=seed, stratify=y
    )
    return Dataset(
        X_train=X_tr,
        X_test=X_te,
        y_train=y_tr.astype(np.int8),
        y_test=y_te.astype(np.int8),
        source="synthetic",
    )


def load_dataset(
    subsample_train: Optional[int] = 100_000,
    subsample_test: Optional[int] = 25_000,
    seed: int = RANDOM_STATE,
    force_synthetic: bool = False,
) -> Dataset:
    """Return a Dataset, preferring real EMBER files when present.

    Args:
        subsample_train: cap on labeled training rows. None loads all labeled.
        subsample_test: cap on test rows. None loads all.
        seed: RNG seed for subsampling and for the synthetic fallback.
        force_synthetic: skip the EMBER path even if files exist (useful for CI).
    """
    if not force_synthetic and _ember_files_present(EMBER_DIR):
        ds = _load_ember(EMBER_DIR, subsample_train, subsample_test, seed)
    else:
        n_train = subsample_train or 20_000
        n_test = subsample_test or 5_000
        ds = _load_synthetic(n_train, n_test, seed)

    log.info(
        "dataset ready: source=%s, X_train=%s, X_test=%s, pos_rate_train=%.3f",
        ds.source,
        ds.X_train.shape,
        ds.X_test.shape,
        float(np.mean(ds.y_train)),
    )
    return ds
