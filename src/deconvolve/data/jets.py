"""Load jet substructure data for Deconvolve training.

Checks `CACHE_DIR` (`.cache/`, or wherever `DECONVOLVE_CACHE_DIR` points) for
per-variable `.npz` files. If missing, invokes `download_jet_data` to fetch
from Zenodo. Loads, subsamples, z-score standardizes (using MC gen-level
statistics only), and builds the train/val/test splits via
`DeconvolveDataset`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

import numpy as np

from ..coretypes import (
    CACHE_DIR,
    CACHE_FILENAMES,
    STANDARD_PRECISION,
    SUBSTRUCTURE_VARIABLES,
    ZXY,
    DatasetSplits,
    Events,
    Populations,
    mc_sample_count,
)
from ..instrumentation import note
from .datasets import DeconvolveDataset
from .download import download_jet_data

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from logging import Logger
    from pathlib import Path

    from numpy.typing import NDArray

    from ..coretypes import EventArray

logger: Logger = logging.getLogger(name=__name__)


def _reject_unordered(variables: Sequence[str], /) -> None:
    """Refuse the containers that silently lose the column order.

    A `set` costs nothing to iterate and everything to reproduce; a duplicate
    name would quietly give two columns the same data under one label; an
    unknown name would only surface as a `KeyError` deep in the load. All three
    are cheap to catch here and expensive to debug from a metrics table.
    """
    if isinstance(variables, (set, frozenset)):
        raise TypeError(
            "variables must be an ordered sequence, not a set: column order is "
            "recorded in config.json and has to survive into another process"
        )
    if len(set(variables)) != len(variables):
        raise ValueError(f"variables contains duplicates: {list(variables)}")
    unknown: list[str] = [v for v in variables if v not in CACHE_FILENAMES]
    if unknown:
        raise ValueError(
            f"unknown jet variables {unknown}; expected from {list(CACHE_FILENAMES)}"
        )
    if not variables:
        raise ValueError("variables must name at least one observable")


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
    *,
    mc_ratio: float = 1.0,
) -> tuple[
    DatasetSplits, int, dict[str, tuple[STANDARD_PRECISION, STANDARD_PRECISION]]
]:
    """Build jet splits with column `i` taken from `variables[i]`.

    `variables` is a `Sequence` and the order is load-bearing: it is the column
    order of every array downstream, `_save_run` records it, and a later
    `deconvolve evaluate` or `deconvolve baseline ibu` must reproduce it exactly
    to label those columns --- or to feed a trained generator its own features.
    Passing a `set` or `frozenset` here is a bug, not a convenience: its
    iteration order depends on per-process randomized string hashes and so
    cannot survive into the second process. A set is refused outright, and
    duplicate and unknown names are refused too.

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
    _reject_unordered(variables)
    n_mc: int = mc_sample_count(n_samples, mc_ratio)
    # A cache downloaded before the observables were computed in
    # STANDARD_PRECISION holds float64. It is narrowed here on every load, so it
    # still works. The standardization statistics below are float32 reductions
    # (pairwise summation keeps them accurate).
    scalar: np.dtype[STANDARD_PRECISION] = np.dtype(STANDARD_PRECISION)

    if missing_jet_caches(variables, cache_dir):
        note("downloaded from Zenodo", to="data")
        logger.info(msg="Jet data not found in cache; downloading from Zenodo.")
        download_jet_data(cache_dir)
    else:
        note("cache hit", to="data")

    n_features: int = len(variables)

    with np.load(file=cache_dir / f"{CACHE_FILENAMES[variables[0]]}.npz") as f:
        nature_avail: int = len(cast(typ="NDArray[np.floating]", val=f["z_true"]))
        mc_avail: int = len(cast(typ="NDArray[np.floating]", val=f["z_gen"]))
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

    std_params: dict[str, tuple[STANDARD_PRECISION, STANDARD_PRECISION]] = {}
    for i, var in enumerate(iterable=variables):
        with np.load(file=cache_dir / f"{CACHE_FILENAMES[var]}.npz") as f:
            col: Mapping[str, NDArray[np.floating]] = cast(
                typ="Mapping[str, NDArray[np.floating]]", val=f
            )
            z_true[:, i] = col["z_true"][:n_samples]
            x_data[:, i] = col["x_data"][:n_samples]
            z_gen[:, i] = col["z_gen"][:n_mc]
            x_sim[:, i] = col["x_sim"][:n_mc]

        # Standardize using MC gen-level statistics only
        mu: STANDARD_PRECISION = z_gen[:, i].mean()
        sigma: STANDARD_PRECISION = z_gen[:, i].std()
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
