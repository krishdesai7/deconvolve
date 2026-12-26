"""Redraw a finished run's figures: `deconvolve plot RUN_DIR`.

The figures are drawn once at the end of `deconvolve train`, which is before
either baseline can have run. The baselines write their weights
(`ibu_weights.npz`, `omnifold_weights.npz`) next to the run's other artifacts
and stop there, so a redraw is what puts their overlays on the plots.
`deconvolve report` does one by itself when the weights have changed; run this
directly after changing the plotting code, which that check does not see.

Nothing is trained and nothing is scored. Everything comes from the run
directory: `config.json` rebuilds the same dataset (same `data_seed`, so the
same test split), and the saved generator and history are reloaded.

```shell
deconvolve plot runs/2026-10-04T022859Z   # one run
deconvolve plot runs                      # every run under runs/
```
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..coretypes import DatasetName, load_run_config
from ..data import gaussian_config_from_params
from ..evaluation import apply_to_runs
from ..instrumentation import SHARED_TIMINGS_FILE, timing
from .train import (
    _display_variables,
    _draw_figures,
    _load_artifacts,
    _prepare_gaussian,
    _prepare_jets,
)

if TYPE_CHECKING:
    from logging import Logger
    from pathlib import Path

    from ..coretypes import DatasetSplits, RunConfig, VarInfo

logger: Logger = logging.getLogger(name=__name__)


def plot_run(run_dir: Path, /) -> None:
    """Redraw one run's figures, with whichever baselines have run by now.

    Timed into `SHARED_TIMINGS_FILE`, not `timings.json`: the figures carry
    every method, so the redraw is no one method's cost. Each run starts its
    recording clean, so a directory of runs does not pile one run's phases
    into the next one's file.
    """
    timing.reset()
    try:
        _plot_run(run_dir)
    finally:
        timing.report()
        timing.write(
            run_dir,
            pass_name="plot",  # ruff: ignore[hardcoded-password-argument]
            filename=SHARED_TIMINGS_FILE,
        )


def _plot_run(run_dir: Path, /) -> None:
    with timing.phase("parse_config"):
        config: RunConfig = load_run_config(run_dir)
    var_info: list[VarInfo] | None = None
    with timing.phase("data"):
        if config.dataset == DatasetName.jets:
            splits: DatasetSplits
            splits, _, var_info = _prepare_jets(
                config.n_samples,
                config.batch_size,
                config.variable_names,
                config.data_seed,
                mc_ratio=config.mc_ratio,
            )
        else:
            splits, _, _ = _prepare_gaussian(
                None,
                gaussian_config_from_params(config.require_gaussian_params()),
                config.batch_size,
                config.n_samples,
                config.data_seed,
                mc_ratio=config.mc_ratio,
            )

    with timing.phase("load"):
        g, history = _load_artifacts(run_dir)
    with timing.phase("plots"):
        _draw_figures(
            run_dir,
            splits,
            g,
            history,
            config.dim,
            var_info,
            config.best_epoch,
            _display_variables(config.dataset, config.variable_names),
            plots=True,
            objective=config.objective,
        )


def plot_runs(run_dir: Path, /) -> None:
    """Redraw a single run's figures, or those of every run inside a directory."""
    apply_to_runs(run_dir, evaluate_one=plot_run, description="plot", log=logger)
