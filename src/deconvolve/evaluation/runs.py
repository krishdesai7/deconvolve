"""Reading completed runs back: their dataset, their weights, their metrics files.

`apply_to_runs` is how every command that takes a run directory also takes a
directory of runs.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from ..coretypes import JOINT_METRICS_KEY, RUN_CONFIG_FILE, DatasetName
from ..data import (
    DeconvolveDataset,
    gaussian_config_from_params,
    load_jet_dataset,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from logging import Logger
    from pathlib import Path
    from typing import Any

    from jax import Array as JaxArray

    from ..coretypes import DatasetSplits, DeconvolveModel, EventArray, RunConfig


logger: Logger = logging.getLogger(name=__name__)


def apply_to_runs(
    run_dir: Path,
    evaluate_one: Callable[[Path], object],
    description: str,
    log: logging.Logger,
) -> None:
    """Apply `evaluate_one` to a single run directory, or to every run inside one.

    A directory is a run if it holds a `config.json`; otherwise it is treated
    as a parent directory of runs. In the multi-run case one failure is logged
    and skipped rather than abandoning the remaining runs.
    """
    if (run_dir / RUN_CONFIG_FILE).exists():
        _ = evaluate_one(run_dir)
        return

    run_dirs: list[Path] = sorted(
        d for d in run_dir.iterdir() if d.is_dir() and (d / RUN_CONFIG_FILE).exists()
    )
    log.info("Found %d runs to %s", len(run_dirs), description)
    for d in run_dirs:
        try:
            _ = evaluate_one(d)
        except Exception:
            log.warning("%s: failed", d.name, exc_info=True)


def load_splits(config: RunConfig) -> DatasetSplits:
    """Rebuild exactly the dataset the run trained on."""
    logger.info("Loading dataset: %s", config.dataset)
    if config.dataset == DatasetName.gaussian:
        return DeconvolveDataset(
            config.batch_size, config.data_seed
        ).generate_gaussian_dataset(
            params=gaussian_config_from_params(config.require_gaussian_params()),
            n_samples=config.n_samples,
            mc_ratio=config.mc_ratio,
        )
    splits, _, _ = load_jet_dataset(
        config.n_samples,
        config.batch_size,
        # In the recorded order: a permuted list is a different dataset.
        variables=config.variable_names,
        seed=config.data_seed,
        mc_ratio=config.mc_ratio,
    )
    return splits


def get_weights(
    g: DeconvolveModel, z_gen: EventArray, chunk_size: int = 10_000
) -> EventArray:
    """Normalized generator weights, mean 1, on the host.

    Chunked because it is the intermediate activations, not the output, that set
    peak memory --- a full-dataset forward pass through a wide hidden layer is
    orders of magnitude larger than the one weight per event it produces. The
    chunks are stitched together and normalized on device, so the only thing
    copied back is the finished vector.
    """
    n: int = len(z_gen)
    chunks: list[JaxArray] = [
        jnp.ravel(a=g(z_gen[start : start + chunk_size]))
        for start in range(0, n, chunk_size)
    ]
    raw: JaxArray = jnp.concatenate(arrays=chunks)
    return np.asarray(a=raw / (jnp.sum(a=raw) / n))


def warn_if_no_joint(run_name: str, filename: str, metrics: Mapping[str, Any]) -> None:
    """Flag a cached metrics file written before the joint metrics existed.

    The cache is left alone rather than recomputed behind the user's back --
    for OmniFold that would mean retraining -- but a report built from it shows
    dashes in the joint table, so the way out is named here.
    """
    if JOINT_METRICS_KEY not in metrics:
        logger.warning(
            "%s: %s predates the joint (sliced Wasserstein) metrics; "
            "rerun with --force to add them",
            run_name,
            filename,
        )
