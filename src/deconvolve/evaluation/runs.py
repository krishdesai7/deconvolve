"""Reading completed runs back: their dataset, their weights, their metrics files.

`apply_to_runs` is how every command that takes a run directory also takes a
directory of runs.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from ..coretypes import JOINT_METRICS_KEY, RUN_CONFIG_FILE
from ..data import load_sample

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


def load_splits(config: RunConfig, run_dir: Path) -> DatasetSplits:
    """Rebuild exactly the splits the run trained on."""
    return load_sample(config, run_dir).splits


def raw_weights(
    g: DeconvolveModel, z_gen: EventArray, chunk_size: int = 10_000
) -> JaxArray:
    """The generator's output, one value per event, not normalized.

    Chunked because it is the intermediate activations, not the output, that set
    peak memory --- a full-dataset forward pass through a wide hidden layer is
    orders of magnitude larger than the one weight per event it produces.
    """
    chunks: list[JaxArray] = [
        jnp.ravel(a=g(z_gen[start : start + chunk_size]))
        for start in range(0, len(z_gen), chunk_size)
    ]
    return jnp.concatenate(arrays=chunks)


def get_weights(
    g: DeconvolveModel, z_gen: EventArray, chunk_size: int = 10_000
) -> EventArray:
    """Normalized generator weights, mean 1, on the host.

    Normalized on device, so the only thing copied back is the finished vector.
    """
    n: int = len(z_gen)
    raw: JaxArray = raw_weights(g, z_gen, chunk_size)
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
