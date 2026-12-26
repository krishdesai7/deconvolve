"""Unfolding from Python: `unfold`, and the result it returns."""

from __future__ import annotations

import copy
import math
import operator
from functools import cached_property
from typing import TYPE_CHECKING, Literal, NamedTuple, cast, get_args

import jax.numpy as jnp
import numpy as np

from ..baselines import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_N_EPOCHS,
    DEFAULT_N_ITERATIONS,
    fit_ibu,
    fit_omnifold,
    ibu_metrics,
)
from ..baselines._shared import split_populations
from ..coretypes import (
    DEFAULT_PURITY_THRESHOLD,
    STANDARD_PRECISION,
    DatasetName,
    MissingTruthError,
    Objective,
)
from ..data import coerce_events, sample_from_events, standardize_like
from ..evaluation import (
    ibu_overlay,
    level_figures,
    loss_figure,
    omnifold_overlay,
    score_run,
    selection_figure,
)
from ..evaluation.runs import get_weights, raw_weights
from ..instrumentation import epoch_progress, phase, session
from ..instrumentation.settings import current
from ..workflows.fitting import TrainSettings, fit
from ..workflows.train import var_info
from .plots import Plot

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any, SupportsFloat, SupportsIndex

    from matplotlib.figure import Figure
    from numpy.typing import ArrayLike

    from ..baselines import OmniFoldResult
    from ..coretypes import (
        DeconvolveModel,
        EventArray,
        IBUResult,
        Observable,
        Populations,
        RunConfig,
        VarInfo,
    )
    from ..data import Sample
    from ..evaluation import BaselineOverlay
    from ..instrumentation import Recorder
    from ..workflows.fitting import Fitted

type Level = Literal["detector", "particle"]
type FigureKind = Literal["detector", "particle", "losses", "selection"]


class Baseline(NamedTuple):
    """What a baseline method makes of the same events.

    Attributes:
        weights: Per MC event of the held-out test split, not of all of them:
            the baselines are fitted on the rest. OmniFold has one per event;
            IBU, which unfolds each observable by itself, has one row per
            observable.
        metrics: Scores on that split, laid out like `Unfolding.metrics`.
    """

    weights: EventArray
    metrics: dict[str, Any]


class _Ran[T](NamedTuple):
    """A baseline this object ran, and how long it took."""

    result: T
    recorder: Recorder | None


class Unfolding:
    """A trained unfolding, returned by `unfold`.

    Nothing is written to disk unless you ask. Running a baseline adds it to
    later figures; otherwise a result does not change.
    """

    def __init__(
        self,
        config: RunConfig,
        *,
        fitted: Fitted | None = None,
        sample: Sample | None = None,
        recorder: Recorder | None = None,
    ) -> None:
        self._config: RunConfig = config
        self._fitted: Fitted | None = fitted
        self._given_sample: Sample | None = sample
        self._recorder: Recorder | None = recorder
        self._ran_ibu: _Ran[IBUResult] | None = None
        self._ran_omnifold: _Ran[OmniFoldResult] | None = None

    @property
    def config(self) -> RunConfig:
        """Every setting of the run, as `config.json` records them."""
        return self._config

    @property
    def seed(self) -> int:
        """The seed the networks started from, drawn at random if none was given."""
        return self._config.seed

    @property
    def best_epoch(self) -> int:
        """The epoch whose networks were kept, counted from 0 as `history` is."""
        return self._config.best_epoch

    @property
    def history(self) -> dict[str, list[float]]:
        """Losses and diagnostics, one value per epoch."""
        return copy.deepcopy(self._history)

    @property
    def generator(self) -> DeconvolveModel:
        """The Keras model behind the weights.

        It takes standardized events and its output is not normalized, so
        `weights_for` is usually what you want.
        """
        return self._generator

    @property
    def weights(self) -> EventArray:
        """One weight per row of `z_gen`, in the order given, with mean 1.

        This covers all of the MC, including the events the networks were
        trained on. `metrics` and the figures use only the held-out test split.
        """
        return self._weights_and_mean[0]

    @property
    def metrics(self) -> dict[str, Any]:
        """Distances to data and to truth, before and after reweighting.

        Computed on the held-out test split, in standardized units, and laid
        out as `metrics.json` is. Computed the first time it is asked for.

        Raises:
            MissingTruthError: There is no `z_truth` to compare with.
        """
        return copy.deepcopy(self._metrics)

    def weights_for(self, z: ArrayLike) -> EventArray:
        """Weigh other events, on the same scale as `weights`.

        Args:
            z: Particle-level events in the units of `z_gen`, with the same
                features in the same order.
        """
        sample: Sample = self._sample
        standardized: EventArray = standardize_like(z, sample.variables, sample.scale)
        with session():
            _, mean = self._weights_and_mean
            return np.asarray(raw_weights(self._generator, standardized) / mean)

    def plot(
        self,
        kind: FigureKind | None = None,
        *,
        observables: Mapping[str, Observable] | None = None,
    ) -> Plot:
        """Draw a figure, which a notebook then shows.

        Args:
            kind: `"detector"` or `"particle"` compares the test split at that
                level, with every baseline that has run. `"losses"` and
                `"selection"` show the training. Both levels by default.
            observables: How to present each observable, by name.

        Raises:
            MissingTruthError: A level was asked for, and there is no `z_truth`.
        """
        if kind is not None and kind not in get_args(FigureKind.__value__):
            kinds: str = ", ".join(get_args(FigureKind.__value__))
            raise ValueError(f"kind must be one of {kinds}, not {kind!r}")
        with session():
            if kind == "losses":
                return Plot.draw(
                    lambda: [loss_figure(self._history, self._config.objective)]
                )
            if kind == "selection":
                return Plot.draw(self._selection_figures)
            self._check_truth()
            levels: tuple[Level, ...] = (
                ("detector", "particle") if kind is None else (kind,)
            )
            info: list[VarInfo] | None = var_info(self._sample, observables or {})
            return Plot.draw(lambda: self._level_figures(levels, info))

    def ibu(
        self,
        *,
        n_iterations: int = 10,
        purity_threshold: float = float(DEFAULT_PURITY_THRESHOLD),
    ) -> Baseline:
        """Unfold with iterative Bayesian unfolding, one observable at a time.

        Args:
            n_iterations: How many iterations.
            purity_threshold: How pure each bin must be, which sets the binning.

        Raises:
            MissingTruthError: There is no `z_truth` to score against.
        """
        self._check_truth()
        with session() as recorder:
            result: IBUResult = fit_ibu(
                split_populations(self._sample.splits),
                self._sample.variables,
                n_iterations=n_iterations,
                purity_threshold=STANDARD_PRECISION(purity_threshold),
            )
        self._ran_ibu = _Ran(result, recorder)
        return Baseline(result.weights, ibu_metrics(result))

    def omnifold(
        self,
        *,
        n_iterations: int = DEFAULT_N_ITERATIONS,
        n_epochs: int = DEFAULT_N_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> Baseline:
        """Unfold with OmniFold.

        It runs in a process of its own, for which `uv` installs TensorFlow the
        first time. That is a large download.

        Args:
            n_iterations: How many iterations.
            n_epochs: How many epochs to train for in each.
            batch_size: How many events per training step.

        Raises:
            MissingTruthError: There is no `z_truth` to score against.
        """
        self._check_truth()
        with session() as recorder:
            result: OmniFoldResult = fit_omnifold(
                split_populations(self._sample.splits),
                self._sample.variables,
                n_iterations=_count("n_iterations", n_iterations),
                n_epochs=_count("n_epochs", n_epochs),
                batch_size=_count("batch_size", batch_size),
            )
        self._ran_omnifold = _Ran(result, recorder)
        return Baseline(result.weights, result.metrics)

    def __repr__(self) -> str:
        config: RunConfig = self._config
        lines: list[str] = [
            f"Unfolding: {config.n_samples} data, {config.n_samples_mc} MC events",
            f"  observables: {', '.join(config.variable_names)}",
            f"  selected: epoch {config.best_epoch + 1} of {config.n_epochs}",
        ]
        sizes: list[float] = self._history.get("val_ess", [])
        if 0 <= config.best_epoch < len(sizes):
            size: float = sizes[config.best_epoch]
            lines.append(f"  effective sample size: {size:.0f} (validation split)")
        baselines: list[str] = [
            name
            for name, result in (
                ("IBU", self._ibu_result()),
                ("OmniFold", self._omnifold_result()),
            )
            if result is not None
        ]
        if baselines:
            lines.append(f"  baselines: {', '.join(baselines)}")
        return "\n".join(lines)

    # What a result is made of. A fit has it in memory.

    @cached_property
    def _sample(self) -> Sample:
        return cast(typ="Sample", val=self._given_sample)

    @cached_property
    def _generator(self) -> DeconvolveModel:
        return cast(typ="Fitted", val=self._fitted).result.g

    @cached_property
    def _history(self) -> dict[str, list[float]]:
        return cast(typ="Fitted", val=self._fitted).history

    @cached_property
    def _weights_and_mean(self) -> tuple[EventArray, float]:
        """The weights, and what the generator's output was divided by."""
        with session():
            raw = raw_weights(self._generator, self._sample.standardized.z_gen)
            mean = float(jnp.sum(a=raw) / len(raw))
            return np.asarray(raw / mean), mean

    @cached_property
    def _metrics(self) -> dict[str, Any]:
        self._check_truth()
        with session(self._recorder), phase("evaluate"):
            return score_run(
                self._generator, self._sample.splits, self._sample.variables
            )

    def _ibu_result(self) -> IBUResult | None:
        return None if self._ran_ibu is None else self._ran_ibu.result

    def _omnifold_result(self) -> OmniFoldResult | None:
        return None if self._ran_omnifold is None else self._ran_omnifold.result

    def _check_truth(self) -> None:
        if self._sample.raw.z_truth is None:
            raise MissingTruthError

    def _overlays(self) -> list[BaselineOverlay]:
        overlays: list[BaselineOverlay] = []
        if (ibu := self._ibu_result()) is not None:
            overlays.append(ibu_overlay(list(ibu.weights)))
        if (omnifold := self._omnifold_result()) is not None:
            overlays.append(omnifold_overlay(omnifold.weights, self._config.dim))
        return overlays

    def _level_figures(
        self, levels: Sequence[Level], info: list[VarInfo] | None, /
    ) -> list[Figure]:
        sample: Sample = self._sample
        test: Populations = sample.splits.test.as_arrays().partition()
        weights: EventArray = get_weights(self._generator, z_gen=test.mc.z)
        overlays: list[BaselineOverlay] = self._overlays()
        return [
            figure
            for level in levels
            for figure in level_figures(
                test,
                weights,
                level,
                var_info=info,
                baselines=overlays,
                # Only the jets have an order of their own to be shown in.
                variables=(
                    sample.variables if sample.dataset == DatasetName.jets else None
                ),
            )
        ]

    def _selection_figures(self) -> list[Figure]:
        if "val_mmd" not in self._history:
            raise ValueError("This run predates epoch selection, so it has no figure")
        return [selection_figure(self._history, self._config.best_epoch)]


def _count(name: str, value: SupportsIndex, /) -> int:
    """`value` as a positive `int`; NumPy's integers cannot go in `config.json`."""
    try:
        count: int = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be a whole number, not {value!r}") from None
    if count < 1:
        raise ValueError(f"{name} must be at least 1, not {count}")
    return count


def _amount(name: str, value: SupportsFloat, /) -> float:
    amount: float = float(value)
    if not (math.isfinite(amount) and amount >= 0):
        raise ValueError(f"{name} must be finite and not negative, not {amount}")
    return amount


def _objective(value: Objective | str, /) -> Objective:
    try:
        return Objective(value)
    except ValueError:
        choices: str = ", ".join(objective.value for objective in Objective)
        raise ValueError(f"objective must be one of {choices}, not {value!r}") from None


def unfold(
    z_gen: ArrayLike,
    x_sim: ArrayLike,
    x_data: ArrayLike,
    *,
    z_truth: ArrayLike | None = None,
    variables: Sequence[str] | None = None,
    n_layers: int = 2,
    hidden_units: int = 64,
    n_epochs: int = 100,
    batch_size: int = 1024,
    n_disc_steps: int = 5,
    lr_g: float = 3e-5,
    lr_d: float = 1e-4,
    lambda_dispersion: float | None = None,
    objective: Objective | str = Objective.bce,
    seed: int | None = None,
    data_seed: int = 42,
) -> Unfolding:
    """Learn weights that make the simulation look like the data.

    Every array has one row per event and one column per observable, and the
    same observables in the same order. One-dimensional input is one observable.
    Give them in whatever units you like: they are standardized here, by
    `z_gen`'s mean and width, and the figures are in your units.

    The settings have the names and defaults of `deconvolve train`. Settings
    files and `DECONVOLVE_TRAIN_*` variables are not read.

    Args:
        z_gen: Simulated events at particle level.
        x_sim: The same events at detector level, row for row.
        x_data: The measured events, at detector level.
        z_truth: The particle level of `x_data`, row for row, where it is known.
            It is only ever used to score the result, never to train. Without it
            there are weights, but no metrics, level figures, baselines or
            report.
        variables: The observables' names. By default the columns' names if
            `z_gen` is a DataFrame, and `dim_0`, `dim_1` and so on if not.
        n_layers: Hidden layers in each network.
        hidden_units: Units in each hidden layer.
        n_epochs: How many epochs to train for. The best one is kept.
        batch_size: How many events per training step.
        n_disc_steps: Discriminator steps for each generator step.
        lr_g: The generator's learning rate.
        lr_d: The discriminator's learning rate.
        lambda_dispersion: The penalty on the variance of the weights. By
            default, the value tuned for the objective.
        objective: `"bce"` or `"wasserstein"`.
        seed: Decides the networks' starting weights and the order of the
            batches. Drawn at random by default, and recorded either way.
        data_seed: Decides which events are held out.

    Raises:
        ValueError: The arrays do not fit together, or a setting is impossible.
            The message names the argument.
    """
    settings = TrainSettings(
        hidden_units=_count("hidden_units", hidden_units),
        n_layers=_count("n_layers", n_layers),
        n_epochs=_count("n_epochs", n_epochs),
        batch_size=_count("batch_size", batch_size),
        n_disc_steps=_count("n_disc_steps", n_disc_steps),
        lr_g=_amount("lr_g", lr_g),
        lr_d=_amount("lr_d", lr_d),
        lambda_dispersion=(
            None
            if lambda_dispersion is None
            else _amount("lambda_dispersion", lambda_dispersion)
        ),
        objective=_objective(objective),
        seed=None if seed is None else operator.index(seed),
        data_seed=operator.index(data_seed),
    )
    with session() as recorder:
        with phase("data", detail="arrays"):
            raw, names = coerce_events(z_gen, x_sim, x_data, z_truth, variables)
            sample: Sample = sample_from_events(
                raw,
                names,
                batch_size=settings.batch_size,
                data_seed=settings.data_seed,
            )
        with epoch_progress(settings.n_epochs, enabled=current().progress) as on_epoch:
            fitted: Fitted = fit(sample, settings, on_epoch=on_epoch)
    return Unfolding(fitted.config, fitted=fitted, sample=sample, recorder=recorder)
