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
    DatasetSplits,
    mc_sample_count,
)
from ..instrumentation import note
from .arrays import RawEvents, standardize
from .datasets import split_events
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


def load_jet_events(
    n_samples: int = 500_000,
    cache_dir: Path = CACHE_DIR,
    variables: Sequence[str] = SUBSTRUCTURE_VARIABLES,
    *,
    mc_ratio: float = 1.0,
) -> RawEvents:
    """The jets in physical units, with column `i` taken from `variables[i]`.

    Downloads them first if they are not cached. See `load_jet_dataset` for the
    arguments and for why the order of `variables` matters.
    """
    _validate_variables(variables)
    n_mc: int = mc_sample_count(n_samples, mc_ratio)
    scalar: np.dtype[STD_PREC] = np.dtype(dtype=STD_PREC)

    if missing_jet_caches(variables, cache_dir):
        note("downloaded from Zenodo", to="data")
        logger.info(msg="Jet data not found in cache; downloading from Zenodo.")
        download_jet_data(cache_dir)
    else:
        note("cache hit", to="data")

    n_features: int = len(variables)

    with np.load(file=cache_dir / f"{CACHE_FILENAMES[variables[0]]}.npz") as f:
        nature_avail: int = len(f["z_true"])
        mc_avail: int = len(f["z_gen"])
    if n_samples > nature_avail:
        raise ValueError(
            f"requested {n_samples} nature events but only {nature_avail} are available"
        )
    if n_mc > mc_avail:
        raise ValueError(
            f"requested {n_mc} MC events (n_samples={n_samples} times "
            f"mc_ratio={mc_ratio:g}) but only {mc_avail} are available"
        )
    logger.info("%d nature and %d MC events", n_samples, n_mc)

    z_true: EventArray = np.empty(shape=(n_samples, n_features), dtype=scalar)
    x_data: EventArray = np.empty(shape=(n_samples, n_features), dtype=scalar)
    z_gen: EventArray = np.empty(shape=(n_mc, n_features), dtype=scalar)
    x_sim: EventArray = np.empty(shape=(n_mc, n_features), dtype=scalar)

    for i, var in enumerate(iterable=variables):
        with np.load(file=cache_dir / f"{CACHE_FILENAMES[var]}.npz") as f:
            z_true[:, i] = f["z_true"][:n_samples]
            x_data[:, i] = f["x_data"][:n_samples]
            z_gen[:, i] = f["z_gen"][:n_mc]
            x_sim[:, i] = f["x_sim"][:n_mc]

    return RawEvents(z_gen=z_gen, x_sim=x_sim, x_data=x_data, z_truth=z_true)


def load_jet_dataset(
    n_samples: int = 500_000,
    batch_size: int = 1024,
    cache_dir: Path = CACHE_DIR,
    variables: Sequence[str] = SUBSTRUCTURE_VARIABLES,
    seed: int = 42,
    *,
    mc_ratio: float = 1.0,
) -> tuple[DatasetSplits, int, dict[str, tuple[STD_PREC, STD_PREC]]]:
    """Build jet splits with column `i` taken from `variables[i]`.

    Training and evaluation must use the same column order recorded in
    `config.json`. Variable names must be unique and known to the cache.

    Each selected substructure variable is z-score standardized using the MC
    gen-level (`z_gen`) mean and std. The same parameters are applied to all
    four arrays (`z_true`, `x_data`, `z_gen`, `x_sim`) to avoid information
    leakage and preserve correlations.

    Args:
        n_samples: Number of nature events to use.
        batch_size: Batch size for the returned splits.
        cache_dir: Directory containing per-variable `.npz` files.
        variables: Which substructure variables to use, **in column order**.
        seed: Dataset seed, controlling the shuffle, the train/val/test split
            and the per-epoch batch order. Independent of the weight-init
            seed passed to `train`.
        mc_ratio: MC events per nature event; see `mc_sample_count`.

    Returns:
        The splits, the feature dimensionality, and the standardization
            parameters `{var_name: (mu, sigma)}`.
    """
    raw: RawEvents = load_jet_events(n_samples, cache_dir, variables, mc_ratio=mc_ratio)
    scaled, scale = standardize(raw)
    return (
        split_events(scaled, batch_size, seed),
        len(variables),
        dict(zip(variables, scale, strict=True)),
    )
