"""`dispersion_split.py` fits its references once, on the first run's sample."""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
from deconvolve.coretypes import STANDARD_PRECISION
from deconvolve.training.models import set_random_seed

from benchmarks.dispersion_split import _load_configs, _ratio
from tests._run_config import run_config_dict

if TYPE_CHECKING:
    from pathlib import Path


def test_runs_with_different_mc_ratios_are_refused(tmp_path: Path) -> None:
    runs: list[Path] = []
    for ratio in (1.0, 5.0):
        run: Path = tmp_path / f"ratio_{ratio}"
        run.mkdir()
        config: str = json.dumps(run_config_dict(mc_ratio=ratio))
        _ = (run / "config.json").write_text(config)
        runs.append(run)
    with pytest.raises(SystemExit, match="mc_ratio"):
        _ = _load_configs(runs)


@pytest.mark.parametrize("n_mc", [1_000, 20_000])
def test_the_reference_ratio_survives_unequal_classes(n_mc: int) -> None:
    """Keras holds out the last rows, which must not be all of one class."""
    rng = np.random.default_rng(seed=0)
    set_random_seed(0)
    nature = rng.normal(loc=0.5, size=(4_000, 1)).astype(STANDARD_PRECISION)
    mc = rng.normal(size=(n_mc, 1)).astype(STANDARD_PRECISION)
    args = argparse.Namespace(
        width=32, depth=2, epochs=15, batch_size=256, lr=3e-3, seed=0, verbose=False
    )

    z = np.linspace(-1.5, 1.5, num=61, dtype=STANDARD_PRECISION)[:, None]
    fitted = _ratio(nature, mc, args)(z)

    # The analytic ratio of the two unit Gaussians, on `_ratio`'s mean-1 scale.
    true = np.exp(0.5 * z.ravel())
    np.testing.assert_allclose(fitted, true / true.mean(), rtol=0.25)
