"""Fitting a sample in memory, and writing the result as a run directory.

`deconvolve train` and `deconvolve.unfold` both go through `fit` and
`write_run`, so a fit is the same whichever one asked for it.
"""

from __future__ import annotations

import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..coretypes import (
    DEFAULT_LAMBDA_DISPERSION,
    LAMBDA_GP,
    RUN_CONFIG_FILE,
    DatasetName,
    Objective,
    RunConfig,
    artifacts_dir,
    write_run_config,
)
from ..data import save_events
from ..instrumentation import phase
from ..training import (
    MMD_SUBSAMPLE,
    bandwidths,
    build_cache,
    mmd_curve,
    save_params,
    subsample_indices,
    train,
)
from ..training.selection import weights_per_epoch

if TYPE_CHECKING:
    from collections.abc import Callable
    from logging import Logger

    from jax._src.basearray import Array
    from numpy.typing import NDArray

    from ..coretypes import DatasetSplits, EventArray, Populations
    from ..data import Sample
    from ..training import TrainResult

logger: Logger = logging.getLogger(name=__name__)


class TrainSettings(NamedTuple):
    """Everything about a fit that is not its events.

    The names and defaults are those of `deconvolve train`.
    """

    hidden_units: int = 64
    n_layers: int = 2
    n_epochs: int = 100
    batch_size: int = 1024
    n_disc_steps: int = 5
    lr_g: float = 3e-5
    lr_d: float = 1e-4
    lambda_dispersion: float | None = None
    objective: Objective = Objective.bce
    seed: int | None = None
    data_seed: int = 42


class Fitted(NamedTuple):
    """A finished fit.

    Attributes:
        result: The networks, and every epoch's parameters.
        history: `result.history`, with the particle-level diagnostic if the
            sample has truth.
        config: What a run directory's `config.json` records.
    """

    result: TrainResult
    history: dict[str, list[float]]
    config: RunConfig


def _particle_curve(
    splits: DatasetSplits,
    result: TrainResult,
) -> tuple[list[float], tuple[float, ...]] | None:
    """Particle-level MMD per epoch: the diagnostic, never the criterion.

    Returns `None` for a real measurement, which has no truth to score
    against. Selection has already happened by the time this runs, so nothing
    the generator saw depends on it.

    Unlike `selection.py`'s detector-level selection, calling `.partition()` here
    is correct: this runs outside the trace, after selection, and needs the
    answer key `selection.py` must never see.
    """
    pops: Populations = splits.val.as_arrays().partition()
    if not pops.has_truth:
        return None
    z_true: EventArray = pops.require_truth()
    z_gen: EventArray = pops.mc.z
    # Seeded off `splits.train.seed` (`data_seed`), the way `selection.py`'s own
    # detector-level draws are: `s`/`s+1` val-detector and `s+2`/`s+3`
    # test-detector are already spoken for, so this uses `s+4`/`s+5`.
    seed: int = splits.train.seed
    i_t: NDArray[np.intp] = subsample_indices(seed + 4, z_true.shape[0], MMD_SUBSAMPLE)
    i_g: NDArray[np.intp] = subsample_indices(seed + 5, z_gen.shape[0], MMD_SUBSAMPLE)
    z_gen_sub: EventArray = z_gen[i_g]
    ref: Array = jnp.asarray(z_true[i_t])
    comp: Array = jnp.asarray(z_gen_sub)
    sigmas: tuple[float, ...] = bandwidths(ref)
    curve: EventArray = mmd_curve(
        build_cache(ref, comp, sigmas=sigmas),
        weights_per_epoch(result.g, result.params, z_gen_sub),
    )[0]
    return curve.tolist(), sigmas


def _finish_run(
    splits: DatasetSplits,
    result: TrainResult,
    /,
) -> tuple[dict[str, list[float]], tuple[float, ...]]:
    """The history with the particle diagnostic merged in, and its bandwidths."""
    history: dict[str, list[float]] = dict(result.history)
    particle: tuple[list[float], tuple[float, ...]] | None = _particle_curve(
        splits, result
    )
    sigmas_particle: tuple[float, ...] = ()
    if particle is not None:
        history["val_mmd_particle"], sigmas_particle = particle
    return history, sigmas_particle


def fit(
    sample: Sample,
    settings: TrainSettings,
    *,
    log_every: int = 1,
    on_epoch: Callable[[int], None] | None = None,
) -> Fitted:
    """Train on a sample and describe the result, writing nothing.

    `settings.batch_size` and `settings.data_seed` were used when the sample was
    split, and are only recorded here.
    """
    lambda_dispersion: float = (
        DEFAULT_LAMBDA_DISPERSION[settings.objective]
        if settings.lambda_dispersion is None
        else settings.lambda_dispersion
    )
    with phase("train"):
        result: TrainResult = train(
            sample.splits,
            sample.dim,
            settings.hidden_units,
            settings.n_layers,
            settings.seed,
            n_epochs=settings.n_epochs,
            n_disc_steps=settings.n_disc_steps,
            lr_g=settings.lr_g,
            lr_d=settings.lr_d,
            lambda_dispersion=lambda_dispersion,
            log_every=log_every,
            objective=settings.objective,
            on_epoch=on_epoch,
        )
        if on_epoch is not None:
            # Callbacks run on a thread of their own, and the last can still be
            # pending when the arrays are ready.
            jax.effects_barrier()
    with phase("particle_mmd"):
        history, sigmas_particle = _finish_run(sample.splits, result)
    n_nature: int = len(sample.raw.x_data)
    return Fitted(
        result=result,
        history=history,
        config=RunConfig(
            batch_size=settings.batch_size,
            n_samples=n_nature,
            mc_ratio=len(sample.raw.z_gen) / n_nature,
            dim=sample.dim,
            dataset=sample.dataset,
            seed=result.seed,
            data_seed=settings.data_seed,
            hidden_units=settings.hidden_units,
            n_layers=settings.n_layers,
            n_epochs=settings.n_epochs,
            n_disc_steps=settings.n_disc_steps,
            lr_g=settings.lr_g,
            lr_d=settings.lr_d,
            lambda_dispersion=lambda_dispersion,
            objective=settings.objective,
            lambda_gp=LAMBDA_GP,
            mmd_subsample=MMD_SUBSAMPLE,
            mmd_sigmas_detector=result.sigmas,
            mmd_sigmas_particle=sigmas_particle,
            mmd_test=result.mmd_test,
            best_epoch=result.best_epoch,
            gaussian_params=sample.gaussian_params,
            variables=(
                None if sample.gaussian_params is not None else sample.variables
            ),
        ),
    )


def _new_run_dir(explicit: Path | None) -> Path:
    """Choose the directory this run's artifacts land in, and claim it.

    A sweep names each run so its arm can be told from the others afterwards.
    An explicit directory is claimed by holding a `config.json`, not by
    existing: the launcher redirects each run's log into the directory before
    training starts, so it is routinely already there and empty.

    The default is a UTC timestamp at second resolution, which is not enough on
    its own. A packed sweep starts runs of identical shape together and they
    finish inside the same second; the `exist_ok=True` this replaces let the
    later run overwrite the earlier one with no error, no warning, and no way
    to tell afterwards which arm had gone missing.
    """
    if explicit is not None:
        if (explicit / RUN_CONFIG_FILE).exists():
            raise FileExistsError(f"{explicit} already holds a finished run")
        explicit.mkdir(parents=True, exist_ok=True)
        return explicit

    stamp: str = datetime.now(tz=UTC).strftime(format="%Y-%m-%dT%H%M%SZ")
    candidate: Path = Path("runs") / stamp
    suffix: int = 0
    while True:
        try:
            # Strict rather than `exist_ok=True`, so the loser of a race
            # between two processes retries instead of clobbering.
            candidate.mkdir(parents=True)
        except FileExistsError:
            suffix += 1
            candidate = candidate.with_name(name=f"{stamp}-{suffix}")
        else:
            return candidate


def write_run(fitted: Fitted, sample: Sample, run_dir: Path | None = None) -> Path:
    """Write models, history and config to a run directory.

    A fresh timestamped one unless `run_dir` names it. The directory stands on
    its own: Gaussian params are stored as covariance matrices, and a user's own
    arrays are stored whole.
    """
    result: TrainResult = fitted.result
    with phase("save"):
        run_dir = _new_run_dir(explicit=run_dir)
        artifacts: Path = artifacts_dir(run_dir)
        result.g.save(filepath=artifacts / "generator.keras")
        result.d.save(filepath=artifacts / "discriminator.keras")
        # Every epoch's parameters, not just the selected one's. `scan` already
        # emitted the stack, so dropping it on the floor would make re-scoring a
        # run under a different criterion cost a full retrain.
        _ = save_params(run_dir, result.params)
        np.savez(
            file=artifacts / "history.npz",
            # Explicit for the reason given in `deconvolve.baselines.ibu`.
            allow_pickle=False,
            **{k: np.array(object=v) for k, v in fitted.history.items()},
        )
        if sample.dataset == DatasetName.arrays:
            _ = save_events(run_dir, sample.raw)
        # Last, because `config.json` is what marks the directory as a run.
        _ = write_run_config(run_dir, fitted.config)
        logger.info("Saved run to %s", run_dir)
        return run_dir


def copy_run(source: Path, run_dir: Path | None = None, /) -> Path:
    """Copy a finished run whole, to a fresh timestamp unless `run_dir` names one.

    Raises:
        FileExistsError: `run_dir` already holds a run.
        ValueError: `run_dir` is inside the run it would copy.
    """
    if run_dir is not None and run_dir.resolve().is_relative_to(source.resolve()):
        if run_dir.resolve() == source.resolve():
            raise FileExistsError(f"{run_dir} already holds this run")
        raise ValueError(f"{run_dir} is inside the run it would be a copy of")
    run_dir = _new_run_dir(explicit=run_dir)
    # `config.json` goes last, as in `write_run`: a copy that fails is not a run.
    _ = shutil.copytree(
        source,
        run_dir,
        dirs_exist_ok=True,
        ignore=lambda folder, _: (
            {RUN_CONFIG_FILE} if Path(folder) == source else set[str]()
        ),
    )
    _ = shutil.copy2(source / RUN_CONFIG_FILE, run_dir)
    logger.info("Copied %s to %s", source, run_dir)
    return run_dir
