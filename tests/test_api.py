"""`unfold` and what it returns, before anything is written to disk."""

from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest
from deconvolve.api import unfolding
from deconvolve.api.unfolding import unfold
from deconvolve.baselines import omnifold_host
from deconvolve.coretypes import MissingTruthError
from deconvolve.data import jet_sample, load_jet_events
from deconvolve.data import sample as sample_module
from deconvolve.evaluation.runs import get_weights
from deconvolve.workflows.fitting import TrainSettings, fit
from matplotlib.text import Text

from tests._api import SMALL, stub_omnifold, toy_arrays, write_jet_cache

if TYPE_CHECKING:
    from pathlib import Path

    from deconvolve.api.plots import Plot
    from deconvolve.api.unfolding import Unfolding
    from deconvolve.data import RawEvents

pytestmark = pytest.mark.slow

type Change = dict[str, Any]


@pytest.fixture(scope="module")
def arrays() -> dict[str, Any]:
    return toy_arrays()


@pytest.fixture(scope="module")
def result(arrays: dict[str, Any]) -> Unfolding:
    return unfold(**arrays, **SMALL)


@pytest.fixture(scope="module")
def truthless(arrays: dict[str, Any]) -> Unfolding:
    return unfold(arrays["z_gen"], arrays["x_sim"], arrays["x_data"], **SMALL)


def _legend(plot: Plot) -> set[str]:
    return {
        text.get_text()
        for text in plot.figures[0].axes[0].findobj(match=Text)
        if isinstance(text, Text)
    }


class TestWeights:
    def test_they_follow_the_input_order(
        self, result: Unfolding, arrays: dict[str, Any]
    ) -> None:
        assert result.weights.shape == (len(arrays["z_gen"]),)
        assert float(result.weights.mean()) == pytest.approx(1.0, abs=1e-5)
        np.testing.assert_allclose(
            result.weights_for(arrays["z_gen"][::-1]), result.weights[::-1], rtol=1e-5
        )

    def test_other_events_are_weighed_on_the_same_scale(
        self, result: Unfolding, arrays: dict[str, Any]
    ) -> None:
        """One event alone would have weight 1 if it were normalized by itself."""
        i = int(np.argmax(np.abs(result.weights - 1)))
        one = result.weights_for(arrays["z_gen"][i : i + 1])
        np.testing.assert_allclose(one, result.weights[i : i + 1], rtol=1e-5)
        assert abs(float(one[0]) - 1) > 1e-4

    def test_the_wrong_number_of_features_is_refused(self, result: Unfolding) -> None:
        with pytest.raises(ValueError, match="3 features"):
            _ = result.weights_for(np.zeros((4, 3)))

    def test_it_is_the_same_path_as_the_jets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache = write_jet_cache(tmp_path, 600)

        def from_cache(n_samples: int, **kwargs: Any) -> RawEvents:
            return load_jet_events(n_samples, cache, **kwargs)

        monkeypatch.setattr(sample_module, "load_jet_events", from_cache)
        raw = load_jet_events(600, cache, ("m", "w"), mc_ratio=1.0)
        ours = unfold(**raw._asdict(), variables=["m", "w"], **SMALL)
        sample = jet_sample(
            ("m", "w"),
            n_samples=600,
            mc_ratio=1.0,
            batch_size=SMALL["batch_size"],
            data_seed=42,
        )
        theirs = fit(sample, TrainSettings(**SMALL))
        np.testing.assert_array_equal(
            ours.weights, get_weights(theirs.result.g, sample.standardized.z_gen)
        )


class TestSettings:
    def test_the_defaults_are_those_of_the_train_command(self) -> None:
        parameters = inspect.signature(unfold).parameters
        for name, default in TrainSettings()._asdict().items():
            assert parameters[name].default == default, name

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"objective": "nope"}, "objective.*bce.*wasserstein"),
            ({"n_epochs": 0}, "n_epochs"),
            ({"n_epochs": 2.5}, "n_epochs"),
            ({"lr_g": -1e-3}, "lr_g"),
            ({"lr_d": float("nan")}, "lr_d"),
            ({"lambda_dispersion": -1}, "lambda_dispersion"),
        ],
        ids=str,
    )
    def test_an_impossible_setting_is_named(
        self, arrays: dict[str, Any], change: Change, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            _ = unfold(**arrays, **{**SMALL, **change})

    def test_settings_files_and_variables_are_ignored(
        self,
        arrays: dict[str, Any],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DECONVOLVE_TRAIN_N_EPOCHS", "7")
        written = tmp_path / "deconvolve.toml"
        _ = written.write_text("[train]\nhidden_units = 9\n")
        root = (logging.root.level, list(logging.root.handlers))

        result = unfold(**arrays, **SMALL)

        assert result.config.n_epochs == SMALL["n_epochs"]
        assert result.config.hidden_units == SMALL["hidden_units"]
        assert list(tmp_path.iterdir()) == [written]
        assert (logging.root.level, list(logging.root.handlers)) == root
        output = capfd.readouterr()
        assert (output.out, output.err) == ("", "")

    def test_numpy_numbers_are_accepted(self, arrays: dict[str, Any]) -> None:
        change: Change = {"seed": np.int64(3), "lr_g": np.float32(1e-3)}
        result = unfold(**arrays, **{**SMALL, **change})
        assert type(result.seed) is int
        assert type(result.config.lr_g) is float


def test_printing_a_result_computes_nothing(
    arrays: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    result = unfold(**arrays, **SMALL)
    monkeypatch.setattr(
        unfolding, "score_run", lambda *_args: pytest.fail("scored the run")
    )
    text = repr(result)
    for expected in ("600", "900", "dim_0, dim_1", "ffective sample size"):
        assert expected in text
    assert f"epoch {result.best_epoch + 1} of 2" in text


def test_changing_what_is_returned_does_not_change_the_result(
    result: Unfolding,
) -> None:
    result.metrics.clear()
    result.history.clear()
    assert result.metrics
    assert result.history


class TestWithoutTruth:
    def test_what_training_gives_is_there(self, truthless: Unfolding) -> None:
        assert len(truthless.weights) == 900
        assert "val_mmd_particle" not in truthless.history
        assert len(truthless.plot("losses").figures) == 1
        assert len(truthless.plot("selection").figures) == 1

    def test_everything_else_says_what_is_missing(self, truthless: Unfolding) -> None:
        kinds: tuple[Literal["detector", "particle"] | None, ...] = (
            None,
            "detector",
            "particle",
        )
        for kind in kinds:
            with pytest.raises(MissingTruthError):
                _ = truthless.plot(kind)
        with pytest.raises(MissingTruthError):
            _ = truthless.metrics
        with pytest.raises(MissingTruthError):
            _ = truthless.ibu()
        with pytest.raises(MissingTruthError):
            _ = truthless.omnifold()


class TestBaselinesAndFigures:
    def test_a_baseline_joins_the_figures(
        self, arrays: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(omnifold_host, "unfold", stub_omnifold)
        result = unfold(**arrays, **SMALL)
        assert not any("IBU" in text for text in _legend(result.plot("detector")))
        ibu = result.ibu()
        omnifold = result.omnifold()

        n_test = omnifold.weights.shape[0]
        assert ibu.weights.shape == (2, n_test)
        assert set(ibu.metrics) == set(omnifold.metrics) == set(result.metrics)
        legend = _legend(result.plot("detector"))
        assert any("IBU" in text for text in legend)
        assert any("OmniFold" in text for text in legend)
        assert "IBU, OmniFold" in repr(result)

    def test_both_levels_are_drawn_by_default(self, result: Unfolding) -> None:
        titles = [figure.get_suptitle() for figure in result.plot().figures]
        assert titles == ["Detector Level", "Particle Level"]

    def test_an_unknown_figure_lists_the_known_ones(self, result: Unfolding) -> None:
        nope: Any = "nope"
        with pytest.raises(ValueError, match="detector, particle, losses, selection"):
            _ = result.plot(nope)


def test_too_few_events_are_refused_in_terms_a_caller_has() -> None:
    with pytest.raises(ValueError, match=r"nature.*more events") as caught:
        _ = unfold(**toy_arrays(n_nature=8), **SMALL)
    assert "n_samples" not in str(caught.value)
