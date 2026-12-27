"""Results on disk: what `save` writes, and what `load` and the shell make of it."""

from __future__ import annotations

import copy
import json
import logging
import re
import shutil
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from deconvolve.api import unfolding
from deconvolve.api.datasets import gaussian
from deconvolve.api.unfolding import load, unfold
from deconvolve.baselines import omnifold_host
from deconvolve.cli import app
from deconvolve.coretypes import MissingTruthError, Observable, read_observables
from deconvolve.instrumentation import Config, timing
from typer.testing import CliRunner

from tests._api import SMALL, stub_omnifold, toy_arrays

if TYPE_CHECKING:
    from pathlib import Path

    from deconvolve.api.unfolding import Unfolding

pytestmark = pytest.mark.slow

needs_tex = pytest.mark.skipif(
    shutil.which("latexmk") is None and shutil.which("pdflatex") is None,
    reason="needs LaTeX",
)

FIGURES = {"detector_level.pdf", "particle_level.pdf", "losses.pdf", "selection.pdf"}


@pytest.fixture(scope="module")
def trained() -> Unfolding:
    return unfold(**toy_arrays(), **SMALL)


@pytest.fixture
def result(trained: Unfolding) -> Unfolding:
    """For tests that only read it, or save it where they please.

    A copy, because a result remembers where it was last saved, and saving it again
    keeps the observables recorded there.
    """
    return copy.copy(trained)


def _fresh(*, truth: bool = True, **change: Any) -> Unfolding:
    arrays = toy_arrays()
    if not truth:
        del arrays["z_truth"]
    return unfold(**arrays, **{**SMALL, **change})


def _shell(*command: object) -> None:
    done = CliRunner().invoke(app, [str(part) for part in command])
    assert done.exit_code == 0, done.output


def _files(run_dir: Path) -> set[str]:
    return {
        str(path.relative_to(run_dir)) for path in run_dir.rglob("*") if path.is_file()
    }


GAUSSIAN = """
mu_gen: [0.0, 1.0]
mu_true: [0.2, 0.8]
sigma_gen: [1.0, 1.5]
sigma_true: [0.9, 1.3]
sigma_detector: [0.5, 0.8]
"""


def _train_gaussian(run_dir: Path) -> Path:
    config = run_dir.with_suffix(".yaml")
    _ = config.write_text(GAUSSIAN)
    timing.enable(True)
    try:
        sizes = ("-n", 600, "-e", 2, "-u", 4, "-l", 1, "-b", 64)
        _shell("train", "--config", config, *sizes, "--run-dir", run_dir)
    finally:
        timing.enable(False)
    return run_dir


class TestSave:
    def test_a_saved_run_loads_as_it_was(
        self, result: Unfolding, tmp_path: Path
    ) -> None:
        run_dir = result.save(tmp_path / "run", plots=False)
        again = load(run_dir)
        np.testing.assert_array_equal(again.weights, result.weights)
        assert again.metrics == result.metrics
        assert again.history == result.history
        assert again.config == result.config

        metrics = run_dir / "artifacts" / "metrics.json"
        before = metrics.read_bytes()
        _shell("evaluate", "--force", run_dir)
        assert metrics.read_bytes() == before

    def test_it_names_itself_by_the_time(
        self, result: Unfolding, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        run_dir = result.save(plots=False)
        assert run_dir.parent.name == "runs"
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{6}Z(-\d+)?", run_dir.name)

    def test_a_tilde_is_the_home_directory(
        self, result: Unfolding, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        assert result.save("~/run", plots=False) == tmp_path / "run"
        assert load("~/run").seed == result.seed
        _ = result.plot("losses").save("~/losses.png")
        assert (tmp_path / "losses.png").exists()
        _ = (tmp_path / "toy.yaml").write_text(GAUSSIAN)
        assert gaussian("~/toy.yaml", n_samples=100)["z_gen"].shape == (100, 2)
        assert not (tmp_path / "~").exists()

    def test_it_never_replaces_a_run(self, result: Unfolding, tmp_path: Path) -> None:
        _ = result.save(str(tmp_path / "run"), plots=False)
        with pytest.raises(FileExistsError):
            _ = result.save(tmp_path / "run")

    def test_the_files_are_those_of_the_train_command(
        self, result: Unfolding, tmp_path: Path
    ) -> None:
        shell = _files(_train_gaussian(tmp_path / "shell"))
        ours = _files(result.save(tmp_path / "ours"))
        assert ours - shell == {"artifacts/events.npz"}
        assert not shell - ours

    def test_the_shell_can_draw_the_figures_later(
        self, result: Unfolding, tmp_path: Path
    ) -> None:
        run_dir = result.save(tmp_path / "run", plots=False)
        assert not list(run_dir.rglob("*.pdf"))
        _shell("plot", run_dir)
        assert {path.name for path in run_dir.rglob("*.pdf")} == FIGURES

    def test_two_results_do_not_mix(self, tmp_path: Path) -> None:
        first, second = _fresh(seed=1), _fresh(seed=2, n_epochs=3)
        runs = [
            r.save(tmp_path / name, plots=False)
            for name, r in (("a", first), ("b", second))
        ]
        timings = [
            json.loads((run / "artifacts" / "timings.json").read_text()) for run in runs
        ]
        for payload in timings:
            names = [p["name"] for p in payload["phases"]]
            assert len(names) == len(set(names))
            assert {"data", "train", "evaluate", "save"} <= set(names)
        assert timings[0] != timings[1]
        for run, r in zip(runs, (first, second), strict=True):
            np.testing.assert_array_equal(load(run).weights, r.weights)
        assert [len(load(run).history["val_d"]) for run in runs] == [2, 3]

    def test_a_failed_drawing_leaves_a_run_that_can_be_drawn_later(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = _fresh()

        def fail(*_: object, **__: object) -> None:
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(unfolding, "draw_figures", fail)
            with pytest.raises(OSError, match="disk full") as caught:
                _ = result.save(tmp_path / "run")
        assert "deconvolve plot" in "".join(caught.value.__notes__)
        assert (tmp_path / "run" / "artifacts" / "timings.json").exists()
        _shell("plot", tmp_path / "run")

    def test_a_failed_copy_is_not_a_run(
        self, result: Unfolding, tmp_path: Path
    ) -> None:
        run_dir = result.save(tmp_path / "run", plots=False)
        again = load(run_dir)
        generator = run_dir / "artifacts" / "generator.keras"
        generator.chmod(0)
        with pytest.raises(shutil.Error):
            _ = again.save(tmp_path / "copy", plots=False)
        assert not (tmp_path / "copy" / "config.json").exists()
        generator.chmod(0o644)
        copy = again.save(tmp_path / "copy", plots=False)
        np.testing.assert_array_equal(load(copy).weights, result.weights)

    def test_timing_can_be_turned_off(self, tmp_path: Path) -> None:
        with Config(timing=False):
            run_dir = _fresh().save(tmp_path / "run", plots=False)
        assert not list(run_dir.rglob("timings*.json"))


class TestBaselines:
    def test_one_run_before_saving_is_saved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(omnifold_host, "unfold", stub_omnifold)
        result = _fresh()
        iterations: Any = np.int64(2)  # as `for n in np.arange(...)` gives
        ibu, omnifold = result.ibu(n_iterations=iterations), result.omnifold()
        run_dir = result.save(tmp_path / "run", plots=False)

        artifacts = run_dir / "artifacts"
        assert (artifacts / "timings_ibu.json").exists()
        assert (artifacts / "timings_omnifold.json").exists()
        assert json.loads((artifacts / "metrics_ibu.json").read_text()) == ibu.metrics
        saved = np.load(artifacts / "omnifold_weights.npz")["weights"]
        np.testing.assert_array_equal(saved, omnifold.weights)
        assert "IBU, OmniFold" in repr(load(run_dir))

    def test_one_run_after_loading_goes_with_the_copy(
        self, result: Unfolding, tmp_path: Path
    ) -> None:
        original = result.save(tmp_path / "run", plots=False)
        before = _files(original)
        again = load(original)
        _ = again.ibu(n_iterations=2)
        copy = again.save(tmp_path / "copy", plots=False)
        assert _files(original) == before
        assert "artifacts/metrics_ibu.json" in _files(copy)

    def test_editing_what_one_returns_changes_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(omnifold_host, "unfold", stub_omnifold)
        result = _fresh()
        runs = {"ibu": result.ibu(n_iterations=2), "omnifold": result.omnifold()}
        for baseline in runs.values():
            baseline.weights[:] = 0
            for scores in baseline.metrics.values():
                scores.clear()
        artifacts = result.save(tmp_path / "run", plots=False) / "artifacts"
        for name in runs:
            with np.load(artifacts / f"{name}_weights.npz") as weights:
                assert all(weights[key].any() for key in weights.files)
            saved = json.loads((artifacts / f"metrics_{name}.json").read_text())
            assert all(saved.values())


GIVEN: dict[str, Observable] = {"dim_0": Observable(title="Mass", bins=7)}


class TestObservables:
    def test_they_stay_with_the_run(self, result: Unfolding, tmp_path: Path) -> None:
        run_dir = result.save(tmp_path / "run", plots=False, observables=GIVEN)
        assert read_observables(run_dir) == GIVEN
        axes = load(run_dir).plot("detector").figures[0].axes
        assert "Mass" in [ax.get_title() for ax in axes]

    def test_a_copy_can_drop_them(self, result: Unfolding, tmp_path: Path) -> None:
        run_dir = result.save(tmp_path / "run", plots=False, observables=GIVEN)
        again = load(run_dir)
        kept = again.save(tmp_path / "kept", plots=False)
        assert read_observables(kept) == GIVEN
        dropped = load(run_dir).save(tmp_path / "bare", plots=False, observables={})
        assert read_observables(dropped) == {}

    def test_plotting_with_them_writes_nothing(
        self, result: Unfolding, tmp_path: Path
    ) -> None:
        run_dir = result.save(tmp_path / "run", plots=False)
        again = load(run_dir)
        before = _files(run_dir)
        axes = again.plot("detector", observables=GIVEN).figures[0].axes
        assert "Mass" in [ax.get_title() for ax in axes]
        assert _files(run_dir) == before

    def test_an_unknown_name_is_refused_before_anything_is_written(
        self, result: Unfolding, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="nope"):
            _ = result.save(tmp_path / "run", observables={"nope": Observable()})
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize("latex", [True, False])
    def test_a_label_that_cannot_be_drawn_is_refused_before_anything_is_written(
        self, result: Unfolding, tmp_path: Path, *, latex: bool
    ) -> None:
        if latex and shutil.which("latex") is None:
            pytest.skip("needs LaTeX")
        bad = {"dim_1": Observable(symbol=r"$\frac{$")}
        with Config(latex=latex):
            with pytest.raises(ValueError, match=r"symbol.*dim_1"):
                _ = result.save(tmp_path / "run", observables=bad)
            assert not list(tmp_path.iterdir())
            _ = result.save(tmp_path / "run", plots=False)
            with pytest.raises(ValueError, match=r"symbol.*dim_1"):
                _ = load(tmp_path / "run").report(observables=bad)
        assert read_observables(tmp_path / "run") == {}


class TestWithoutTruth:
    def test_what_there_is_gets_saved(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        result = _fresh(truth=False)
        with caplog.at_level(logging.INFO), Config(log_level="info"):
            run_dir = result.save(tmp_path / "run")
        names = {path.name for path in run_dir.rglob("*")}
        assert {"losses.pdf", "selection.pdf", "history.npz", "events.npz"} <= names
        assert not {"metrics.json", "detector_level.pdf", "particle_level.pdf"} & names
        assert "z_truth" in caplog.text

        again = load(run_dir)
        np.testing.assert_array_equal(again.weights, result.weights)
        with pytest.raises(MissingTruthError):
            _ = again.metrics

    def test_a_report_is_refused_before_anything_is_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Training may populate JAX's compilation cache in the working directory.
        result = _fresh(truth=False)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(MissingTruthError):
            _ = result.report()
        assert not list(tmp_path.iterdir())


class TestLoad:
    def test_a_run_from_the_shell(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_dir = _train_gaussian(tmp_path / "shell")
        with monkeypatch.context() as patch:
            patch.setattr(
                unfolding, "load_sample", lambda *_args: pytest.fail("built the data")
            )
            again = load(str(run_dir))
            assert len(again.history["val_d"]) == again.config.n_epochs
            assert "600 data" in repr(again)
            assert again.metrics
        assert again.weights.shape == (600,)
        assert again.weights.mean() == pytest.approx(1.0, abs=1e-5)

        copy = again.save(tmp_path / "copy")
        assert _files(copy) == _files(run_dir)

    def test_a_run_survives_a_change_of_directory(
        self, result: Unfolding, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        _ = result.save("run", plots=False)
        again = load("run")
        (tmp_path / "elsewhere").mkdir()
        monkeypatch.chdir(tmp_path / "elsewhere")
        assert len(again.weights) == 900

    def test_a_directory_that_is_not_a_run(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match=r"config\.json"):
            _ = load(tmp_path)

    def test_a_copy_cannot_go_inside_the_original(
        self, result: Unfolding, tmp_path: Path
    ) -> None:
        run_dir = result.save(tmp_path / "run", plots=False)
        with pytest.raises(ValueError, match="inside"):
            _ = load(run_dir).save(run_dir / "copy")


@needs_tex
def test_a_report_follows_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    result = _fresh()
    pdf = result.report()
    assert pdf.name == "report.pdf"
    assert pdf.exists()
    tex = pdf.parent / "artifacts" / "report.tex"
    before = tex.read_text()

    metrics = result.ibu(n_iterations=2).metrics
    assert result.report(observables={"dim_0": Observable(symbol="$Q$")}) == pdf
    after = tex.read_text()
    assert metrics
    assert "$Q$" in after
    assert after != before
    assert (pdf.parent / "artifacts" / "metrics_ibu.json").exists()
    assert len(list((tmp_path / "runs").iterdir())) == 1
    assert "Wall clock" not in capfd.readouterr().out
