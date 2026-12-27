"""Without `z_truth` you can train, and everything else says so at once."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from deconvolve.baselines import fit_ibu, fit_omnifold, omnifold_host
from deconvolve.cli import app
from deconvolve.coretypes import (
    DEFAULT_PURITY_THRESHOLD,
    ArrayData,
    MissingTruthError,
    Split,
    UnfoldingPopulations,
)
from deconvolve.data import coerce_events, sample_from_events
from deconvolve.workflows.fitting import TrainSettings, fit, write_run
from typer.testing import CliRunner

from tests._api import toy_arrays

if TYPE_CHECKING:
    from pathlib import Path

    from deconvolve.data import Sample

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def sample() -> Sample:
    arrays = toy_arrays()
    raw, names = coerce_events(arrays["z_gen"], arrays["x_sim"], arrays["x_data"])
    return sample_from_events(
        raw, ArrayData(variables=names), batch_size=64, data_seed=42
    )


@pytest.fixture(scope="module")
def truthless_run(sample: Sample, tmp_path_factory: pytest.TempPathFactory) -> Path:
    settings = TrainSettings(
        hidden_units=4, n_layers=1, n_epochs=1, batch_size=64, seed=0
    )
    run_dir: Path = tmp_path_factory.mktemp("truthless") / "run"
    return write_run(fit(sample, settings), sample, run_dir)


@pytest.mark.parametrize(
    "command",
    [
        ["evaluate"],
        ["plot"],
        ["report"],
        ["report", "--no-compile"],
        ["baseline", "ibu"],
        ["baseline", "omnifold"],
        ["train", "--load-run"],
    ],
    ids=" ".join,
)
def test_the_shell_says_what_is_missing(
    command: list[str], truthless_run: Path
) -> None:
    before = {p: p.read_bytes() for p in truthless_run.rglob("*") if p.is_file()}
    result = CliRunner().invoke(app, [*command, str(truthless_run)])
    assert result.exit_code == 2
    assert "z_truth" in result.output
    assert "Traceback" not in result.output
    after = {p: p.read_bytes() for p in truthless_run.rglob("*") if p.is_file()}
    assert after == before


def test_baselines_refuse_before_they_fit(
    sample: Sample, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = UnfoldingPopulations(
        fit=sample.splits.select(Split.FIT).partition(),
        test=sample.splits.select(Split.TEST).partition(),
    )
    monkeypatch.setattr(
        omnifold_host, "unfold", lambda **_k: pytest.fail("started the worker")
    )
    with pytest.raises(MissingTruthError):
        _ = fit_omnifold(data, ("a", "b"), n_iterations=1, n_epochs=1, batch_size=8)
    with pytest.raises(MissingTruthError):
        _ = fit_ibu(
            data,
            ("a", "b"),
            n_iterations=1,
            purity_threshold=DEFAULT_PURITY_THRESHOLD,
        )
