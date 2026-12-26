"""Tests for describing observables: what is drawn and printed for each one."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from deconvolve.coretypes import (
    JET_OBS,
    STANDARD_PRECISION,
    DatasetName,
    Observable,
    describe,
    read_observables,
    write_observables,
)
from deconvolve.data import coerce_events, sample_from_events
from deconvolve.evaluation import plotting
from deconvolve.reporting import render
from deconvolve.reporting.inputs import recording
from deconvolve.workflows import report as report_workflow
from deconvolve.workflows.train import figure_inputs, var_info

from tests._api import toy_arrays
from tests._run_config import run_config_dict

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path
    from typing import Any

    from deconvolve.data import Sample


def _sample(variables: tuple[str, ...], dataset: DatasetName) -> Sample:
    raw, _ = coerce_events(**toy_arrays())
    return sample_from_events(
        raw, variables, batch_size=64, data_seed=0, dataset=dataset
    )


def _panel(sample: Sample, given: Mapping[str, Observable], i: int) -> Any:
    test = sample.splits.test.as_arrays().partition()
    weights = np.ones(len(test.mc), dtype=STANDARD_PRECISION)
    level = plotting._Level(
        test.data,
        test.mc.x,
        weights,
        plotting._DETECTOR,
        var_info(sample, given),
        [],
    )
    return plotting._panel_spec(level, i), test


class TestDescribe:
    def test_a_jet_keeps_what_is_not_overridden(self) -> None:
        given = {"m": Observable(xlim=(10, 20))}
        described = describe(DatasetName.jets, ("m", "w"), given)
        assert described["m"].title == "Jet Mass"
        assert described["m"].xlim == pytest.approx((10, 20))
        assert described["w"] == JET_OBS["w"]

    def test_a_users_own_column_called_m_is_not_a_jet_mass(self) -> None:
        assert describe(DatasetName.arrays, ("m",), {}) == {"m": Observable()}

    def test_an_unknown_name_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"'mass'.*m, w"):
            _ = describe(DatasetName.arrays, ("m", "w"), {"mass": Observable()})


@pytest.mark.parametrize(
    "bad",
    [
        {"xlim": (1, 1)},
        {"xlim": (0, math.inf)},
        {"xlim": (2, 1)},
        {"bins": 0},
        {"bins": 20.5},
        {"title": 3},
        {"symbol": 3},
    ],
    ids=str,
)
def test_an_impossible_axis_is_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(bad))):
        _ = Observable(**bad)


def test_descriptions_round_trip(tmp_path: Path) -> None:
    # Limits read off an array are NumPy scalars, which JSON cannot hold.
    limits: Any = (np.float32(0), np.float32(75))
    bins: Any = np.int64(30)
    given = {"m": Observable(title="Mass", xlim=limits, bins=bins)}
    _ = write_observables(tmp_path, given)
    assert read_observables(tmp_path) == given
    assert read_observables(tmp_path / "elsewhere") == {}


def test_an_undescribed_column_shows_its_whole_range_in_its_own_units() -> None:
    panel, test = _panel(_sample(("m", "w"), DatasetName.arrays), {}, 0)
    assert len(panel.bins) == 51
    assert (panel.title, panel.xlabel) == ("m", "m")
    # The toy is centred on 50; standardized it would be centred on 0.
    assert panel.nature.mean() == pytest.approx(50.3, abs=0.5)
    both = np.concatenate([panel.nature, panel.mc])
    assert panel.bins[0] == pytest.approx(both.min())
    assert panel.bins[-1] == pytest.approx(both.max())
    assert len(test.data) == len(panel.nature)


def test_a_description_decides_the_panel() -> None:
    given = {"w": Observable(title="Width", symbol="$w$", xlim=(45, 55), bins=10)}
    panel, _ = _panel(_sample(("m", "w"), DatasetName.arrays), given, 1)
    assert (panel.title, panel.xlabel) == ("Width", "$w$")
    np.testing.assert_allclose(panel.bins, np.linspace(45, 55, 11))


def test_a_jet_panel_is_what_it_was() -> None:
    panel, _ = _panel(_sample(("m", "w"), DatasetName.jets), {}, 0)
    assert (panel.title, panel.xlabel) == ("Jet Mass", r"$m$ [GeV]")
    np.testing.assert_allclose(panel.bins, np.linspace(0, 75, 21))


def test_the_report_labels_and_orders_a_users_own_columns(
    tmp_path: Path, make_reference_run: Callable[..., Path]
) -> None:
    """`w`, `m`: both are jet names, and jets would be shown the other way round."""
    config = run_config_dict(dataset="arrays", variables=["w", "m", "jet_mass"], dim=3)
    run_dir = make_reference_run(tmp_path / "run", config)
    source = render(run_dir)
    assert "IRC-safe" not in source
    assert str(JET_OBS["m"].symbol) not in source
    assert "w, m, " in source
    assert r"jet\_mass" in source

    given = {"m": Observable(symbol=r"$M_\ast$")}
    _ = write_observables(run_dir, given)
    assert r"w, $M_\ast$, " in render(run_dir)


def test_editing_the_descriptions_makes_the_figures_stale(
    reference_run: Path,
) -> None:
    _ = write_observables(reference_run, {"m": Observable(bins=5)})
    with recording(reference_run, "figures", figure_inputs(reference_run)):
        pass
    assert report_workflow.stale_figures(reference_run) == []
    _ = write_observables(reference_run, {"m": Observable(bins=6)})
    assert report_workflow.stale_figures(reference_run) == ["observables.json changed"]
