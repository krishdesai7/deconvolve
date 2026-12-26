"""What `import deconvolve` offers, and the samples that come with it."""

from __future__ import annotations

import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from typing import TYPE_CHECKING, Any

import deconvolve as dcv
import numpy as np
import pytest
from deconvolve.api import datasets as datasets_module
from deconvolve.coretypes import JET_OBS
from deconvolve.data import load_jet_events

from tests._api import SMALL, write_jet_cache

if TYPE_CHECKING:
    from pathlib import Path

    from deconvolve.data import RawEvents


def test_the_root_is_the_api() -> None:
    assert set(dcv.__all__) == {
        "Config",
        "Observable",
        "Unfolding",
        "datasets",
        "load",
        "unfold",
    }
    assert all(getattr(dcv, name) is not None for name in dcv.__all__)


@pytest.mark.slow
def test_the_toy_goes_straight_into_unfold() -> None:
    toy = dcv.datasets.gaussian(n_samples=600, mc_ratio=1.5)
    result = dcv.unfold(**toy, **SMALL)  # pyrefly: ignore[open-unpacking]
    assert result.weights.shape == (900,)
    assert result.config.variable_names == ("dim_0",)


def test_the_default_toy_is_the_quickstarts() -> None:
    toy = dcv.datasets.gaussian(n_samples=20_000)
    truth = toy["z_truth"]
    assert truth is not None
    assert toy["z_gen"].mean() == pytest.approx(0.5, abs=0.03)
    assert toy["z_gen"].std() == pytest.approx(0.9, abs=0.03)
    assert truth.mean() == pytest.approx(0.0, abs=0.03)
    assert truth.std() == pytest.approx(1.0, abs=0.03)
    smearing = toy["x_sim"] - toy["z_gen"]
    assert smearing.std() == pytest.approx(0.5, abs=0.03)


def test_the_jets_are_in_physical_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = write_jet_cache(tmp_path, 300)

    def from_cache(n_samples: int, **kwargs: Any) -> RawEvents:
        return load_jet_events(n_samples, cache, **kwargs)

    monkeypatch.setattr(datasets_module, "load_jet_events", from_cache)
    jets = dcv.datasets.jets(["w", "m"], n_samples=200, mc_ratio=1.5)
    assert jets["variables"] == ["w", "m"]
    assert (len(jets["x_data"]), len(jets["x_sim"])) == (200, 300)
    # Not standardized: a gamma distribution is positive.
    assert np.all(jets["z_gen"] > 0)
    with pytest.raises(ValueError, match="nope"):
        _ = dcv.datasets.jets(["nope"], n_samples=200)


def test_the_jets_come_with_their_descriptions() -> None:
    assert dcv.datasets.JET_OBSERVABLES is JET_OBS
    assert isinstance(JET_OBS["m"], dcv.Observable)


def test_the_console_script_still_works() -> None:
    script = shutil.which("deconvolve")
    assert script is not None
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [script, "--help"], capture_output=True, text=True, check=True
    )
    assert "train" in done.stdout


def test_importing_it_sets_up_no_logging() -> None:
    code = "import logging, deconvolve; print(logging.root.handlers)"
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"
