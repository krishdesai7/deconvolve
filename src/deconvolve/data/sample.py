"""One run's events, ready for the networks and still traceable to their units.

`load_sample` is the only place that turns a recorded `RunConfig` back into
events, so every command that revisits a run sees what it was trained on.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..coretypes import (
    ARTIFACTS_DIR,
    STANDARD_PRECISION,
    DatasetName,
    MissingTruthError,
    artifacts_dir,
)
from .arrays import RawEvents, standardize
from .config import gaussian_config_from_params
from .datasets import DeconvolveDataset, split_events
from .jets import load_jet_events

if TYPE_CHECKING:
    from logging import Logger
    from pathlib import Path
    from typing import Final

    from ..coretypes import DatasetSplits, GaussianConfig, GaussianParams, RunConfig
    from .arrays import Scale

logger: Logger = logging.getLogger(name=__name__)

EVENTS_FILE: Final = "events.npz"
"""The events of an `arrays` run, under its artifacts. No other run has one."""


class Sample(NamedTuple):
    """The events of one run, in every form its consumers need.

    Attributes:
        raw: Physical units, in the order the events were given.
        standardized: The same rows as the networks see them. For a Gaussian
            these are the physical values.
        scale: What takes `standardized` back to `raw`, per column.
        splits: `standardized`, shuffled and cut into train, val and test.
        variables: The columns' names.
        gaussian_params: Present exactly when `dataset` is Gaussian.
    """

    raw: RawEvents
    standardized: RawEvents
    scale: Scale
    splits: DatasetSplits
    dataset: DatasetName
    variables: tuple[str, ...]
    gaussian_params: GaussianParams | None = None

    @property
    def dim(self) -> int:
        """How many features the events have."""
        return len(self.variables)


def sample_from_events(
    raw: RawEvents,
    variables: tuple[str, ...],
    *,
    batch_size: int,
    data_seed: int,
    dataset: DatasetName = DatasetName.arrays,
) -> Sample:
    """Standardize and split events in physical units."""
    standardized, scale = standardize(raw)
    return Sample(
        raw=raw,
        standardized=standardized,
        scale=scale,
        splits=split_events(standardized, batch_size, data_seed),
        dataset=dataset,
        variables=variables,
    )


def jet_sample(
    variables: tuple[str, ...],
    *,
    n_samples: int,
    mc_ratio: float,
    batch_size: int,
    data_seed: int,
) -> Sample:
    """The jets, downloaded first if they are not cached."""
    return sample_from_events(
        load_jet_events(n_samples, variables=variables, mc_ratio=mc_ratio),
        variables,
        batch_size=batch_size,
        data_seed=data_seed,
        dataset=DatasetName.jets,
    )


def gaussian_sample(
    params: GaussianConfig,
    *,
    n_samples: int,
    mc_ratio: float,
    batch_size: int,
    data_seed: int,
) -> Sample:
    """A Gaussian toy, which the networks see as drawn."""
    raw: RawEvents = DeconvolveDataset(batch_size, data_seed).gaussian_events(
        params, n_samples, mc_ratio
    )
    unscaled: tuple[STANDARD_PRECISION, STANDARD_PRECISION] = (
        STANDARD_PRECISION(0),
        STANDARD_PRECISION(1),
    )
    return Sample(
        raw=raw,
        standardized=raw,
        scale=(unscaled,) * params.dim,
        splits=split_events(raw, batch_size, data_seed),
        dataset=DatasetName.gaussian,
        variables=tuple(f"dim_{i}" for i in range(params.dim)),
        gaussian_params=params.to_params(),
    )


def save_events(run_dir: Path, raw: RawEvents, /) -> Path:
    """Write a run's own events, without a `z_truth` entry if there is none."""
    path: Path = artifacts_dir(run_dir) / EVENTS_FILE
    given = {k: v for k, v in raw._asdict().items() if v is not None}
    np.savez(file=path, allow_pickle=False, **given)
    return path


def _events_path(run_dir: Path, /) -> Path:
    path: Path = run_dir / ARTIFACTS_DIR / EVENTS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. This run was trained on its own arrays, so "
            "nothing else can rebuild them"
        )
    return path


def check_truth(config: RunConfig, run_dir: Path) -> None:
    """Raise `MissingTruthError` if a run has no truth, without loading it.

    Only a user's own arrays can lack one.
    """
    if config.dataset != DatasetName.arrays:
        return
    with np.load(file=_events_path(run_dir), allow_pickle=False) as saved:
        if "z_truth" not in saved.files:
            raise MissingTruthError


def load_events(run_dir: Path, /) -> RawEvents:
    """Read back what `save_events` wrote.

    Raises:
        FileNotFoundError: The run has no events of its own.
    """
    with np.load(file=_events_path(run_dir), allow_pickle=False) as saved:
        return RawEvents(
            z_gen=saved["z_gen"],
            x_sim=saved["x_sim"],
            x_data=saved["x_data"],
            z_truth=saved.get("z_truth"),
        )


def load_sample(config: RunConfig, run_dir: Path) -> Sample:
    """Rebuild exactly the events a run was trained on."""
    logger.info("Loading dataset: %s", config.dataset)
    if config.dataset == DatasetName.gaussian:
        return gaussian_sample(
            gaussian_config_from_params(config.require_gaussian_params()),
            n_samples=config.n_samples,
            mc_ratio=config.mc_ratio,
            batch_size=config.batch_size,
            data_seed=config.data_seed,
        )
    if config.dataset == DatasetName.jets:
        return jet_sample(
            # In the recorded order: a permuted list is a different dataset.
            config.variable_names,
            n_samples=config.n_samples,
            mc_ratio=config.mc_ratio,
            batch_size=config.batch_size,
            data_seed=config.data_seed,
        )
    return sample_from_events(
        load_events(run_dir),
        config.variable_names,
        batch_size=config.batch_size,
        data_seed=config.data_seed,
    )
