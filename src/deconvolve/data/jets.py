"""Load jet substructure data for Deconvolve training.

Checks `CACHE_DIR` for per-variable `.npz`. If missing, invokes `download_jet_data` to
fetch from Zenodo. Loads, subsamples, z-score standardizes using MC gen statistics only,
and builds the train/val/test splits via `DeconvolveDataset`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from ..coretypes import (
    CACHE_DIR,
    CACHE_FILENAMES,
    STD_PREC,
    SUBSTRUCTURE_VARIABLES,
    ZXY,
    DatasetSplits,
    Events,
    Populations,
)
from ..instrumentation import note
from .datasets import DeconvolveDataset
from .download import download_jet_data

if TYPE_CHECKING:
    from collections.abc import Sequence
    from logging import Logger
    from pathlib import Path

    from ..coretypes import EventArray

logger: Logger = logging.getLogger(name=__name__)


def _validate_variables(variables: Sequence[str], /) -> None:
    if not variables:
        raise ValueError("variables must name at least one observable")
    if len(set(variables)) != len(variables):
        raise ValueError(f"variables contains duplicates: {variables}")
    if unknown := [v for v in variables if v not in CACHE_FILENAMES]:
        raise ValueError(
            f"unknown jet variables {unknown}; expected from {list(CACHE_FILENAMES)}"
        )


def missing_jet_caches(
    variables: Sequence[str], cache_dir: Path = CACHE_DIR
) -> list[str]:
    """The `variables` whose `.npz` is not in `cache_dir`, so would be downloaded."""
    return [
        v for v in variables if not (cache_dir / f"{CACHE_FILENAMES[v]}.npz").exists()
    ]


def load_jet_dataset(
    n_samples: int = 500_000,
    batch_size: int = 1024,
    cache_dir: Path = CACHE_DIR,
    variables: Sequence[str] = SUBSTRUCTURE_VARIABLES,
    seed: int = 42,
) -> tuple[DatasetSplits, int, dict[str, tuple[STD_PREC, STD_PREC]]]:
    """Build jet splits with column `i` taken from `variables[i]`.

    Training and evaluation must use the same column order recorded in
    `config.json`. Variable names must be unique and known to the cache.

    Each selected substructure variable is z-score standardized using the MC
    gen-level (`z_gen`) mean and std. The same parameters are applied to all
    four arrays (`z_true`, `x_data`, `z_gen`, `x_sim`) to avoid information
    leakage and preserve correlations.

    Args:
        n_samples: Number of events to use per class (data and MC).
        batch_size: Batch size for the returned splits.
        cache_dir: Directory containing per-variable `.npz` files.
        variables: Which substructure variables to use, **in column order**.
        seed: Dataset seed, controlling the shuffle, train/val/test split and per-epoch
            batch order. Independent of the weight-init seed passed to `train`.

    Returns:
        The splits, the feature dimensionality, and the standardization
            parameters `{var_name: (mu, sigma)}`.
    """
    _validate_variables(variables)
    scalar: np.dtype[STD_PREC] = np.dtype(dtype=STD_PREC)

    if missing_jet_caches(variables, cache_dir):
        note("downloaded from Zenodo", to="data")
        logger.info(msg="Jet data not found in cache; downloading from Zenodo.")
        download_jet_data(cache_dir)
    else:
        note("cache hit", to="data")

    n_features: int = len(variables)

    with np.load(file=cache_dir / f"{CACHE_FILENAMES[variables[0]]}.npz") as f:
        n_avail: int = min(len(f["z_true"]), len(f["z_gen"]))
    if n_samples > n_avail:
        raise ValueError(f"Requested {n_samples} samples but only {n_avail} available.")

    z_true: EventArray = np.empty(shape=(n_samples, n_features), dtype=scalar)
    x_data: EventArray = np.empty(shape=(n_samples, n_features), dtype=scalar)
    z_gen: EventArray = np.empty(shape=(n_samples, n_features), dtype=scalar)
    x_sim: EventArray = np.empty(shape=(n_samples, n_features), dtype=scalar)

    std_params: dict[str, tuple[STD_PREC, STD_PREC]] = {}
    for i, var in enumerate(iterable=variables):
        with np.load(file=cache_dir / f"{CACHE_FILENAMES[var]}.npz") as f:
            z_true[:, i] = f["z_true"][:n_samples]
            x_data[:, i] = f["x_data"][:n_samples]
            z_gen[:, i] = f["z_gen"][:n_samples]
            x_sim[:, i] = f["x_sim"][:n_samples]

        # Standardize using MC Gen. statistics only
        mu: STD_PREC = z_gen[:, i].mean()
        sigma: STD_PREC = z_gen[:, i].std()
        std_params[var] = (mu, sigma)

        z_true[:, i] = (z_true[:, i] - mu) / sigma
        x_data[:, i] = (x_data[:, i] - mu) / sigma
        z_gen[:, i] = (z_gen[:, i] - mu) / sigma
        x_sim[:, i] = (x_sim[:, i] - mu) / sigma

    data: ZXY = Populations(
        mc=Events(z_gen, x_sim), data=x_data, truth=z_true
    ).interleave()

    splits: DatasetSplits = DeconvolveDataset(batch_size, seed).splits_from_data(data)
    return splits, n_features, std_params
