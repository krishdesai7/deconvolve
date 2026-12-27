from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import msgspec
import numpy as np

from ..coretypes import (
    OBSERVABLES_FILE,
    RUN_CONFIG_FILE,
    DatasetName,
    GaussianParams,
    JetData,
    Objective,
    VarInfo,
    artifacts_dir,
    describe,
    load_run_config,
    read_observables,
)
from ..data import (
    check_truth,
    gaussian_sample,
    jet_sample,
    load_sample,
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
from ..training.models import load_model
from .fitting import TrainSettings, fit, write_run

if TYPE_CHECKING:
    from collections.abc import Mapping
    from logging import Logger
    from pathlib import Path
    from typing import Any, Final

    from ..coretypes import DeconvolveModel, Observable, RunConfig
    from ..data import Sample
    from .fitting import Fitted


logger: Logger = logging.getLogger(name=__name__)

FIGURES: Final = ("detector_level.pdf", "particle_level.pdf", "losses.pdf")
"""The figures every run has; `selection.pdf` needs a `val_mmd` history."""


def _generate_sample(
    dataset: DatasetName,
    config: Path | None,
    variables: tuple[str, ...],
    *,
    n_samples: int,
    mc_ratio: float,
    batch_size: int,
    data_seed: int,
) -> Sample:
    """The events of a fresh run, as the command line describes them."""
    if dataset == DatasetName.jets:
        return jet_sample(
            variables,
            n_samples=n_samples,
            mc_ratio=mc_ratio,
            batch_size=batch_size,
            data_seed=data_seed,
        )
    if dataset != DatasetName.gaussian:
        raise ValueError(f"cannot generate the {dataset.value} dataset")
    if config is None:
        raise ValueError("Gaussian mode requires --config path/to/config.yaml")
    return gaussian_sample(
        parse_gaussian_config(config),
        n_samples=n_samples,
        mc_ratio=mc_ratio,
        batch_size=batch_size,
        data_seed=data_seed,
    )


def var_info(
    sample: Sample, given: Mapping[str, Observable] | None = None, /
) -> list[VarInfo] | None:
    """How to draw each observable in its own units.

    `None` for a Gaussian toy that nobody has described, which gets the
    dimension-numbered panels instead.
    """
    if isinstance(sample.dataset, GaussianParams) and not given:
        return None
    described: dict[str, Observable] = describe(
        sample.dataset.name, sample.variables, given or {}
    )
    return [
        VarInfo(name=name, observable=described[name], mu=float(mu), sigma=float(sigma))
        for name, (mu, sigma) in zip(sample.variables, sample.scale, strict=True)
    ]


def _reject_conflicting_outputs(load_run: Path | None, run_dir: Path | None) -> None:
    """Refuse the flag combination where one of the two could only be ignored.

    A reload writes back into the directory it read, so an output directory has
    nowhere to apply. A flag that silently does nothing inside a sweep script is
    the same class of bug as the clobber `--run-dir` exists to prevent.
    """
    if load_run is not None and run_dir is not None:
        raise ValueError("--run-dir has no meaning with --load-run")


def _load_artifacts(run_dir: Path) -> tuple[DeconvolveModel, dict[str, list[float]]]:
    """Reload a finished run's generator and training history."""
    artifacts: Path = artifacts_dir(run_dir)
    g: DeconvolveModel = load_model(artifacts / "generator.keras")
    logger.info("Loaded run from %s", run_dir)
    return g, load_history(run_dir)


def load_history(run_dir: Path, /) -> dict[str, list[float]]:
    """A finished run's losses and diagnostics, one list per column."""
    path: Path = artifacts_dir(run_dir) / "history.npz"
    with np.load(file=path, allow_pickle=False) as saved:
        return {key: values.tolist() for key, values in saved.items()}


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
            artifacts / OBSERVABLES_FILE,
        ]
    )


def draw_figures(
    run_dir: Path,
    sample: Sample,
    g: DeconvolveModel,
    history: dict[str, list[float]],
    best_epoch: int,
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

    The two levels are skipped if there is no truth to compare with.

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
    baselines: list[BaselineOverlay] = _load_baseline_weights(run_dir, sample.dim)
    artifacts: Path = artifacts_dir(run_dir)
    with recording(run_dir, "figures", inputs):
        if sample.raw.z_truth is not None:
            plot_levels(
                sample.splits.test,
                g,
                detector_path=artifacts / "detector_level.pdf",
                particle_path=artifacts / "particle_level.pdf",
                var_info=var_info(sample, read_observables(run_dir)),
                baselines=baselines,
                # Only the jets have an order of their own to be shown in.
                variables=(
                    sample.variables if isinstance(sample.dataset, JetData) else None
                ),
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
    under the default timestamp has no directory until `write_run` makes one,
    and if it dies first the table on stderr is all there is.
    """
    _reject_conflicting_outputs(load_run, run_dir)
    if load_run is not None:
        # A reload redraws and rescores, and trains nothing.
        check_truth(load_run_config(load_run), load_run)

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
    saved: RunConfig | None = None
    if load_run is not None:
        saved = load_run_config(load_run)
        objective = saved.objective

    with phase("data"):
        # Which branch this took --- cache hit, generated, downloaded --- is
        # filled in from inside the loaders, which know and this does not.
        sample: Sample = (
            load_sample(saved, load_run)
            if saved is not None and load_run is not None
            else _generate_sample(
                dataset,
                config,
                variables,
                n_samples=n_samples,
                mc_ratio=mc_ratio,
                batch_size=batch_size,
                data_seed=data_seed,
            )
        )

    if saved is not None and load_run is not None:
        run_dir = load_run
        with phase("load"):
            g, history = _load_artifacts(run_dir)
        best_epoch: int = saved.best_epoch
    else:
        fitted: Fitted = fit(
            sample,
            TrainSettings(
                hidden_units=hidden_units,
                n_layers=n_layers,
                n_epochs=n_epochs,
                batch_size=batch_size,
                n_disc_steps=n_disc_steps,
                lr_g=lr_g,
                lr_d=lr_d,
                lambda_dispersion=lambda_dispersion,
                objective=objective,
                seed=seed,
                data_seed=data_seed,
            ),
            log_every=log_every,
        )
        g: DeconvolveModel = fitted.result.g
        history = fitted.history
        best_epoch = fitted.config.best_epoch
        run_dir = write_run(
            # The ratio as it was asked for, which the counts only round.
            fitted._replace(
                config=msgspec.structs.replace(
                    fitted.config, mc_ratio=mc_ratio, origins=origins
                )
            ),
            sample,
            run_dir,
        )

    with phase("plots"):
        draw_figures(
            run_dir,
            sample,
            g,
            history,
            best_epoch,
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
