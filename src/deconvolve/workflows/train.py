from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from ..coretypes import (
    JET_OBS,
    LAMBDA_GP,
    RUN_CONFIG_FILE,
    STANDARD_PRECISION,
    DatasetName,
    Objective,
    RunConfig,
    VarInfo,
    artifacts_dir,
    load_run_config,
    write_run_config,
)
from ..data import (
    DeconvolveDataset,
    gaussian_config_from_params,
    load_jet_dataset,
    parse_gaussian_config,
)
from ..evaluation import (
    BaselineOverlay,
    evaluate_run,
    ibu_overlay,
    omnifold_overlay,
    plot_levels,
    plot_losses,
    plot_selection,
)
from ..instrumentation import SHARED_PHASES, SHARED_TIMINGS_FILE, phase, report, write
from ..reporting.inputs import hash_files, recording
from ..training import (
    MMD_SUBSAMPLE,
    bandwidths,
    build_cache,
    mmd_curve,
    save_params,
    subsample_indices,
    train,
)
from ..training.models import load_model
from ..training.selection import weights_per_epoch

if TYPE_CHECKING:
    from logging import Logger
    from typing import Any, Final

    from jax._src.basearray import Array
    from numpy.typing import NDArray

    from ..coretypes import (
        DatasetSplits,
        DeconvolveModel,
        EventArray,
        GaussianConfig,
        GaussianParams,
        Populations,
    )
    from ..training import TrainResult


logger: Logger = logging.getLogger(name=__name__)

FIGURES: Final = ("detector_level.pdf", "particle_level.pdf", "losses.pdf")
"""The figures every run has; `selection.pdf` needs a `val_mmd` history."""


def _prepare_gaussian(
    config: Path | None,
    saved_config: GaussianConfig | None,
    batch_size: int,
    n_samples: int,
    data_seed: int,
    *,
    mc_ratio: float,
) -> tuple[DatasetSplits, int, GaussianConfig]:
    """Build Gaussian splits from a reloaded run's config, or from a YAML file.

    Returns:
        The splits, the dimensionality, and the parsed Gaussian params. The
            last is so a fresh run can record them in its own `config.json`.
    """
    builder: DeconvolveDataset = DeconvolveDataset(
        batch_size=batch_size, seed=data_seed
    )
    if saved_config is not None:
        gaussian_params: GaussianConfig = saved_config
        splits: DatasetSplits = builder.generate_gaussian_dataset(
            params=saved_config, n_samples=n_samples, mc_ratio=mc_ratio
        )
    else:
        if config is None:
            raise ValueError("Gaussian mode requires --config path/to/config.yaml")
        gaussian_params = parse_gaussian_config(config)
        splits = builder.generate_gaussian_dataset(
            config_path=config, n_samples=n_samples, mc_ratio=mc_ratio
        )
    return splits, gaussian_params.dim, gaussian_params


def _prepare_jets(
    n_samples: int,
    batch_size: int,
    variables: tuple[str, ...],
    data_seed: int,
    *,
    mc_ratio: float,
) -> tuple[DatasetSplits, int, list[VarInfo]]:
    """Build jet splits plus the per-variable metadata the plots need."""
    std_params: dict[str, tuple[STANDARD_PRECISION, STANDARD_PRECISION]]
    splits, dim, std_params = load_jet_dataset(
        n_samples=n_samples,
        batch_size=batch_size,
        variables=variables,
        seed=data_seed,
        mc_ratio=mc_ratio,
    )
    var_info: list[VarInfo] = [
        VarInfo(
            xlim=JET_OBS[v].xlim,
            xlabel=JET_OBS[v].xlabel,
            symbol=JET_OBS[v].symbol,
            mu=float(std_params[v][0]),
            sigma=float(std_params[v][1]),
        )
        for v in variables
    ]
    return splits, dim, var_info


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


def _reject_conflicting_outputs(load_run: Path | None, run_dir: Path | None) -> None:
    """Refuse the flag combination where one of the two could only be ignored.

    A reload writes back into the directory it read, so an output directory has
    nowhere to apply. A flag that silently does nothing inside a sweep script is
    the same class of bug as the clobber `--run-dir` exists to prevent.
    """
    if load_run is not None and run_dir is not None:
        raise ValueError("--run-dir has no meaning with --load-run")


def _save_run(
    result: TrainResult,
    history: dict[str, list[float]],
    config: RunConfig,
    *,
    run_dir: Path | None = None,
) -> Path:
    """Write models, history and config to a run directory.

    A fresh timestamped one unless `run_dir` names it. Gaussian params are
    stored as covariance matrices so runs are self-contained and reloadable
    without the original YAML.
    """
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
            **{k: np.array(object=v) for k, v in history.items()},
        )
        # Last, because `config.json` is what marks the directory as a run.
        _ = write_run_config(run_dir, config)
        logger.info("Saved run to %s", run_dir)
        return run_dir


def _load_artifacts(run_dir: Path) -> tuple[DeconvolveModel, dict[str, list[float]]]:
    """Reload a finished run's generator and training history."""
    artifacts: Path = artifacts_dir(run_dir)
    g: DeconvolveModel = load_model(artifacts / "generator.keras")
    history: dict[str, list[float]] = {
        k: v.tolist() for k, v in np.load(file=artifacts / "history.npz").items()
    }
    logger.info("Loaded run from %s", run_dir)
    return g, history


def _display_variables(
    dataset: DatasetName, variables: tuple[str, ...]
) -> tuple[str, ...] | None:
    """Column names for `_plot_level`'s presentation order, or `None`.

    Only a jet run has named columns; a Gaussian run's `variables` argument is
    unused filler, and passing it through would give `display_order` real
    names to (fail to) match against instead of the `dim_i` identity it falls
    back to.
    """
    return variables if dataset == DatasetName.jets else None


def figure_inputs(run_dir: Path, /) -> dict[str, str]:
    """Hashes of the files a run's figures are drawn from, baselines included."""
    artifacts: Path = artifacts_dir(run_dir)
    return hash_files(
        [
            run_dir / RUN_CONFIG_FILE,
            artifacts / "generator.keras",
            artifacts / "history.npz",
            artifacts / "ibu_weights.npz",
            artifacts / "omnifold_weights.npz",
        ]
    )


def _draw_figures(
    run_dir: Path,
    splits: DatasetSplits,
    g: DeconvolveModel,
    history: dict[str, list[float]],
    dim: int,
    var_info: list[VarInfo] | None,
    best_epoch: int,
    variables: tuple[str, ...] | None,
    /,
    *,
    plots: bool,
    objective: Objective = Objective.bce,
) -> None:
    """Draw a run's figures, unless plots are turned off.

    Matplotlib is a large share of a short run's wall clock and none of it is
    needed to score one, so plots can be turned off for hyperparameter sweeps,
    bootstrapping, etc. The artifacts are already on disk by then, so
    `deconvolve plot` on the same directory draws them later.

    The guard lives here rather than at the call site because the baseline
    overlays are part of the same decision: `_load_baseline_weights` exists
    only to feed these three calls.

    `plot_selection` is skipped -- rather than left to raise `KeyError` -- when
    `val_mmd` is absent from `history`: a run saved before this branch has no
    MMD columns at all, and `--load-run` must still be able to replot it. This
    is the same treatment `CLAUDE.md` already documents for the `val_g` column
    that `plot_losses` deliberately never reads.
    """
    if not plots:
        return
    # Hashed before the files are read, so a baseline finishing mid-draw leaves
    # the figures stale instead of recorded as including it.
    inputs: dict[str, str] = figure_inputs(run_dir)
    baselines: list[BaselineOverlay] = _load_baseline_weights(run_dir, dim)
    artifacts: Path = artifacts_dir(run_dir)
    with recording(run_dir, "figures", inputs):
        plot_levels(
            splits.test,
            g,
            detector_path=artifacts / "detector_level.pdf",
            particle_path=artifacts / "particle_level.pdf",
            var_info=var_info,
            baselines=baselines,
            variables=variables,
        )
        plot_losses(history, save_path=artifacts / "losses.pdf", objective=objective)
        if "val_mmd" in history:
            plot_selection(history, best_epoch, save_path=artifacts / "selection.pdf")
        else:
            logger.debug(msg="No val_mmd in history, skipping selection.pdf")


def _load_baseline_weights(
    run_dir: Path,
    dim: int,
) -> list[BaselineOverlay]:
    """Every baseline that has left weights in this run directory.

    Presence is the whole mechanism, and it is deliberate: neither baseline
    runs on the `deconvolve train` path, so the figures a fresh run draws have no
    overlay, and re-drawing them after a baseline has run puts one there.
    `deconvolve plot <run_dir>` is that re-draw (as is `train --load-run`) ---
    it reloads the saved generator instead of training, and picks up whatever
    `*_weights.npz` files exist by then.

    The order is the drawing order, so the overlays are stacked
    least-to-most-recent rather than by which is expected to win.
    """
    artifacts: Path = artifacts_dir(run_dir)
    baselines: list[BaselineOverlay] = []

    ibu_path: Path = artifacts / "ibu_weights.npz"
    if ibu_path.exists():
        ibu_data: dict[str, Any] = np.load(file=ibu_path)
        # One vector per observable: IBU unfolds each separately.
        baselines.append(
            ibu_overlay(weights=[ibu_data[f"weights_{i}"] for i in range(dim)])
        )
        logger.info("Loaded IBU weights from %s", ibu_path)

    omnifold_path: Path = artifacts / "omnifold_weights.npz"
    if omnifold_path.exists():
        omnifold_data: dict[str, Any] = np.load(file=omnifold_path)
        # One vector for all observables: OmniFold reweights events, not
        # observables, so `omnifold_overlay` repeats it across the dimensions.
        baselines.append(omnifold_overlay(omnifold_data["weights"], dim))
        logger.info("Loaded OmniFold weights from %s", omnifold_path)

    return baselines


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


def run(
    batch_size: int,
    n_samples: int,
    config: Path | None,
    dataset: DatasetName,
    variables: tuple[str, ...],
    load_run: Path | None,
    hidden_units: int,
    n_layers: int,
    seed: int | None,
    data_seed: int,
    *,
    mc_ratio: float,
    n_epochs: int,
    n_disc_steps: int,
    lr_g: float,
    lr_d: float,
    lambda_dispersion: float,
    log_every: int,
    plots: bool,
    run_dir: Path | None,
    origins: dict[str, str] | None = None,
    objective: Objective = Objective.bce,
) -> None:
    """Train (or reload) one run, then report where its wall clock went.

    The timing report is in a `finally` because a run that fell over is exactly
    the one whose breakdown is worth having --- the phase that raised is
    recorded with the time it burned before it did.

    `timings.json` needs a directory to land in. `--run-dir` and `--load-run`
    both name one up front, so a crash there still gets a file; a fresh run
    under the default timestamp has no directory until `_save_run` makes one,
    and if it dies first the table on stderr is all there is.
    """
    _reject_conflicting_outputs(load_run, run_dir)

    written_to: Path | None = load_run or run_dir
    try:
        written_to = _pipeline(
            batch_size,
            n_samples,
            config,
            dataset,
            variables,
            load_run,
            hidden_units,
            n_layers,
            seed,
            data_seed,
            mc_ratio=mc_ratio,
            n_epochs=n_epochs,
            n_disc_steps=n_disc_steps,
            lr_g=lr_g,
            lr_d=lr_d,
            lambda_dispersion=lambda_dispersion,
            log_every=log_every,
            plots=plots,
            run_dir=run_dir,
            origins=origins,
            objective=objective,
        )
    finally:
        report()
        if written_to is not None:
            pass_name: str = "load" if load_run is not None else "train"
            # The figures overlay every method, so drawing them is not
            # Deconvolve's cost; see `SHARED_TIMINGS_FILE`.
            write(
                written_to,
                pass_name=pass_name,
                keep=lambda name: name not in SHARED_PHASES,
            )
            write(
                written_to,
                pass_name=pass_name,
                filename=SHARED_TIMINGS_FILE,
                keep=lambda name: name in SHARED_PHASES,
            )


def _pipeline(
    batch_size: int,
    n_samples: int,
    config: Path | None,
    dataset: DatasetName,
    variables: tuple[str, ...],
    load_run: Path | None,
    hidden_units: int,
    n_layers: int,
    seed: int | None,
    data_seed: int,
    *,
    mc_ratio: float,
    n_epochs: int,
    n_disc_steps: int,
    lr_g: float,
    lr_d: float,
    lambda_dispersion: float,
    log_every: int,
    plots: bool,
    run_dir: Path | None,
    origins: dict[str, str] | None = None,
    objective: Objective = Objective.bce,
) -> Path:
    """The run itself, returning the directory its artifacts landed in."""
    # Each dataset fills in only its own metadata, but the plots and the saved
    # config are handed both, so the other one has to exist as None.
    gaussian_params: GaussianParams | None = None
    recorded_variables: tuple[str, ...] | None = None
    var_info: list[VarInfo] | None = None

    # When loading a saved run, read config from that run and rebuild the
    # Gaussian params it recorded, so a reload never re-parses --config (which
    # may not even be passed, or may have since changed on disk).
    saved_gaussian_config: GaussianConfig | None = None
    # No `TrainResult` on the reload path, so `best_epoch` has to come from
    # what training recorded.
    saved_best_epoch: int = -1
    if load_run is not None:
        run_dir = Path(load_run)
        saved_config: RunConfig = load_run_config(run_dir)
        dataset: DatasetName = saved_config.dataset
        n_samples: int = saved_config.n_samples
        mc_ratio: float = saved_config.mc_ratio
        batch_size: int = saved_config.batch_size
        dim: int = saved_config.dim
        data_seed: int = saved_config.data_seed
        saved_best_epoch = saved_config.best_epoch
        objective = saved_config.objective
        if dataset == DatasetName.jets:
            variables = saved_config.variable_names
        else:
            saved_gaussian_config = gaussian_config_from_params(
                saved_config.require_gaussian_params()
            )

    with phase("data"):
        # Which branch this took --- cache hit, generated, downloaded --- is
        # filled in from inside the loaders, which know and this does not.
        if dataset == DatasetName.gaussian:
            splits, dim, parsed = _prepare_gaussian(
                config,
                saved_gaussian_config,
                batch_size,
                n_samples,
                data_seed,
                mc_ratio=mc_ratio,
            )
            gaussian_params = parsed.to_params()
        elif dataset == DatasetName.jets:
            splits, dim, var_info = _prepare_jets(
                n_samples, batch_size, variables, data_seed, mc_ratio=mc_ratio
            )
            recorded_variables = variables
        else:
            raise ValueError(f"Unknown dataset: {dataset!r}")

    if load_run is not None:
        run_dir = Path(load_run)
        with phase("load"):
            g, history = _load_artifacts(run_dir)
        best_epoch: int = saved_best_epoch
    else:
        with phase("train"):
            result: TrainResult = train(
                splits,
                dim,
                hidden_units,
                n_layers,
                seed,
                n_epochs=n_epochs,
                n_disc_steps=n_disc_steps,
                lr_g=lr_g,
                lr_d=lr_d,
                lambda_dispersion=lambda_dispersion,
                log_every=log_every,
                objective=objective,
            )
        g: DeconvolveModel = result.g
        best_epoch = result.best_epoch
        with phase("particle_mmd"):
            history, sigmas_particle = _finish_run(splits, result)
        run_dir = _save_run(
            result,
            history,
            RunConfig(
                batch_size=batch_size,
                n_samples=n_samples,
                mc_ratio=mc_ratio,
                dim=dim,
                dataset=dataset,
                seed=result.seed,
                data_seed=data_seed,
                hidden_units=hidden_units,
                n_layers=n_layers,
                n_epochs=n_epochs,
                n_disc_steps=n_disc_steps,
                lr_g=lr_g,
                lr_d=lr_d,
                lambda_dispersion=lambda_dispersion,
                objective=objective,
                lambda_gp=LAMBDA_GP,
                mmd_subsample=MMD_SUBSAMPLE,
                mmd_sigmas_detector=result.sigmas,
                mmd_sigmas_particle=sigmas_particle,
                mmd_test=result.mmd_test,
                best_epoch=result.best_epoch,
                gaussian_params=gaussian_params,
                variables=recorded_variables,
                origins=origins,
            ),
            run_dir=run_dir,
        )

    with phase("plots"):
        _draw_figures(
            run_dir,
            splits,
            g,
            history,
            dim,
            var_info,
            best_epoch,
            _display_variables(dataset, variables),
            plots=plots,
            objective=objective,
        )

    # Metrics (run last so failures don't block plots/checkpoints)
    with phase("evaluate"):
        try:
            _ = evaluate_run(run_dir, force=(load_run is None))
        except Exception:
            logger.exception(msg="Metric evaluation failed")

    return run_dir
