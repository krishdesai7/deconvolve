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

from ..coretypes import load_run_config
from ..evaluation import apply_to_runs
from ..instrumentation import SHARED_TIMINGS_FILE, timing
from .train import (
    _display_variables,
    _draw_figures,
    _load_artifacts,
    _prepare_data,
)

if TYPE_CHECKING:
    from logging import Logger
    from pathlib import Path

    from ..coretypes import RunConfig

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
    with timing.phase("data"):
        splits, var_info = _prepare_data(
            config.dataset, config.batch_size, config.n_samples, config.data_seed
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
            _display_variables(config.dataset),
            plots=True,
            objective=config.objective,
        )


def plot_runs(run_dir: Path, /) -> None:
    """Redraw a single run's figures, or those of every run inside a directory."""
    apply_to_runs(run_dir, evaluate_one=plot_run, description="plot", log=logger)
