"""Tests for fitting a sample in memory, and for writing the fit to a run."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import numpy as np
import pytest
from deconvolve import cli
from deconvolve.coretypes import (
    ArrayData,
    JetData,
    Objective,
    load_run_config,
)
from deconvolve.data import coerce_events, load_events, sample_from_events
from deconvolve.evaluation.runs import get_weights
from deconvolve.workflows.fitting import TrainSettings, fit, write_run

from tests._api import toy_arrays

if TYPE_CHECKING:
    from pathlib import Path

    from deconvolve.coretypes import EventArray
    from deconvolve.data import Sample
    from deconvolve.workflows.fitting import Fitted

SMALL = TrainSettings(
    hidden_units=4, n_layers=1, n_epochs=2, batch_size=64, n_disc_steps=2, seed=1
)


def _sample(*, truth: bool = True) -> Sample:
    arrays = toy_arrays(n_mc=901)
    if not truth:
        arrays["z_truth"] = None
    raw, names = coerce_events(**arrays)
    return sample_from_events(
        raw, ArrayData(variables=names), batch_size=64, data_seed=42
    )


def _weights(fitted: Fitted, sample: Sample) -> EventArray:
    return get_weights(fitted.result.g, sample.standardized.z_gen)


def test_the_callback_sees_every_epoch_and_changes_nothing() -> None:
    sample = _sample()
    seen: list[int] = []
    watched = fit(sample, SMALL, on_epoch=seen.append)
    plain = fit(sample, SMALL)
    assert seen == [1, 2]
    np.testing.assert_array_equal(_weights(watched, sample), _weights(plain, sample))


def test_the_config_describes_the_fit() -> None:
    config = fit(_sample(), SMALL).config
    assert config.dataset == ArrayData(variables=("dim_0", "dim_1"))
    assert (config.n_samples, config.n_samples_mc) == (600, 901)
    assert (config.seed, config.data_seed, config.n_epochs) == (1, 42, 2)
    assert config.origins is None


@pytest.mark.parametrize(
    ("objective", "expected"), [(Objective.bce, 0.015), (Objective.wasserstein, 0.5)]
)
def test_the_dispersion_default_follows_the_objective(
    objective: Objective, expected: float
) -> None:
    fitted = fit(_sample(), SMALL._replace(objective=objective, n_epochs=1))
    assert fitted.config.lambda_dispersion == pytest.approx(expected)


def test_without_truth_there_is_no_particle_level_history() -> None:
    fitted = fit(_sample(truth=False), SMALL)
    assert "val_mmd_particle" not in fitted.history
    assert fitted.config.mmd_sigmas_particle == ()


def test_a_written_run_carries_its_own_events(tmp_path: Path) -> None:
    sample = _sample()
    fitted = fit(sample, SMALL)
    run_dir = write_run(fitted, sample, tmp_path / "run")
    assert load_run_config(run_dir) == fitted.config
    np.testing.assert_array_equal(load_events(run_dir).z_gen, sample.raw.z_gen)


def test_a_generated_sample_is_not_stored(tmp_path: Path) -> None:
    sample = _sample()._replace(dataset=JetData(variables=("m", "w")))
    run_dir = write_run(fit(sample, SMALL), sample, tmp_path / "run")
    assert not (run_dir / "artifacts" / "events.npz").exists()


def test_settings_match_the_train_command() -> None:
    options = inspect.signature(cli.train_command).parameters
    for name, default in TrainSettings()._asdict().items():
        assert options[name].default == default, name
