"""Tests for runs that carry their own events."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import numpy as np
import pytest
from deconvolve.cli import app
from deconvolve.coretypes import ArrayData, RunConfig
from deconvolve.data import (
    coerce_events,
    load_events,
    load_sample,
    sample_from_events,
    save_events,
)
from typer.testing import CliRunner

from tests._api import toy_arrays
from tests._run_config import run_config_dict

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from deconvolve.coretypes import DatasetSplits
    from deconvolve.data import RawEvents


def _raw(n_mc: int = 900, *, truth: bool = True) -> RawEvents:
    arrays = toy_arrays(n_mc=n_mc)
    if not truth:
        arrays["z_truth"] = None
    return coerce_events(**arrays)[0]


def _config(**overrides: Any) -> RunConfig:
    values = run_config_dict(dataset="arrays", **overrides)
    return msgspec.convert(values, type=RunConfig)


def _rows(splits: DatasetSplits) -> list[np.ndarray[Any, Any]]:
    return [
        array
        for split in (splits.train, splits.val, splits.test)
        for events in [split.as_arrays()]
        for array in (events.z, events.x, events.y)
    ]


def test_an_arrays_run_names_its_columns() -> None:
    assert _config(variables=["a", "b"]).variable_names == ("a", "b")


def test_an_arrays_run_must_have_variables_and_no_gaussian_params() -> None:
    gaussian = run_config_dict()["dataset"]
    values = run_config_dict(dataset="arrays")
    mixed = {**values["dataset"], "mu_gen": gaussian["mu_gen"]}
    with pytest.raises(msgspec.ValidationError, match="mu_gen"):
        _ = msgspec.convert({**values, "dataset": mixed}, type=RunConfig)
    empty: list[str] = []
    for bad in ({"name": "arrays"}, {"name": "arrays", "variables": empty}):
        with pytest.raises(msgspec.ValidationError, match="variable"):
            _ = msgspec.convert({**values, "dataset": bad}, type=RunConfig)


def test_events_round_trip(tmp_path: Path) -> None:
    raw = _raw()
    _ = save_events(tmp_path, raw)
    for before, after in zip(raw, load_events(tmp_path), strict=True):
        assert before is not None
        assert after is not None
        np.testing.assert_array_equal(before, after)


def test_absent_truth_stays_absent(tmp_path: Path) -> None:
    path = save_events(tmp_path, _raw(truth=False))
    with np.load(path) as saved:
        assert sorted(saved) == ["x_data", "x_sim", "z_gen"]
    assert load_events(tmp_path).z_truth is None


def test_a_run_rebuilds_the_splits_it_was_trained_on(tmp_path: Path) -> None:
    raw = _raw(n_mc=901)
    _ = save_events(tmp_path, raw)
    config = _config(
        n_samples=600, mc_ratio=901 / 600, data_seed=5, variables=["a", "b"]
    )
    assert config.n_samples_mc == 901

    built = sample_from_events(
        raw, ArrayData(variables=("a", "b")), batch_size=64, data_seed=5
    )
    rebuilt = load_sample(config, tmp_path)

    assert rebuilt.dataset == ArrayData(variables=("a", "b"))
    for ours, theirs in zip(_rows(built.splits), _rows(rebuilt.splits), strict=True):
        np.testing.assert_array_equal(ours, theirs)


def test_missing_events_are_named(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"events\.npz"):
        _ = load_sample(_config(), tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        ["train", "--dataset", "arrays"],
        ["uncertainty", "run", "0", "design", "--dataset", "arrays"],
        ["uncertainty", "freeze", "design", "--dataset", "arrays"],
    ],
    ids=["train", "run", "freeze"],
)
def test_the_shell_cannot_generate_arrays(
    command: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 2
    assert "dcv.unfold" in result.output


def test_neither_can_a_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _ = (tmp_path / "deconvolve.toml").write_text('[train]\ndataset = "arrays"\n')
    result = CliRunner().invoke(app, ["train"])
    assert result.exit_code == 2
    assert "dcv.unfold" in result.output
