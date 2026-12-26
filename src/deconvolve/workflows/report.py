"""Bring a run's PDF up to date: `deconvolve report RUN_DIR`.

The one command to run after adding a baseline. It redraws the figures if
their inputs have changed since they were drawn, then recompiles the PDF if
anything in it has. `reporting.inputs` holds the record both checks read.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..coretypes import ARTIFACTS_DIR, DatasetName, load_run_config
from ..data import check_truth, missing_jet_caches
from ..reporting import build_report
from ..reporting.inputs import changes
from .plot import plot_run
from .train import FIGURES, figure_inputs

if TYPE_CHECKING:
    from logging import Logger
    from pathlib import Path

    from ..coretypes import RunConfig

logger: Logger = logging.getLogger(name=__name__)


def _stale_figures(run_dir: Path, /) -> list[str]:
    """Why the run's figures need redrawing; empty if they do not."""
    absent: list[str] = [
        f"{name} does not exist"
        for name in FIGURES
        if not (run_dir / ARTIFACTS_DIR / name).exists()
    ]
    return absent or changes(run_dir, "figures", figure_inputs(run_dir))


def report_run(
    run_dir: Path, /, *, force: bool = False, compile_pdf: bool = True
) -> Path:
    """Redraw stale figures, then build the report.

    `compile_pdf=False` leaves the figures alone: it exists for machines
    without TeX, and the figures are typeset with TeX too.

    Raises:
        FileNotFoundError: the figures are stale and the jet data needed to
            redraw them is not cached. A report should not start a download.
    """
    config: RunConfig = load_run_config(run_dir)
    check_truth(config, run_dir)
    if compile_pdf and (why := _stale_figures(run_dir)):
        if config.dataset == DatasetName.jets and missing_jet_caches(
            config.variable_names
        ):
            msg: str = (
                f"{run_dir}: the figures are out of date ({'; '.join(why)}), and the "
                "jet data needed to redraw them is not cached here. Run "
                f"`deconvolve plot {run_dir}` to download it and redraw them."
            )
            raise FileNotFoundError(msg)
        logger.info("%s: redrawing figures: %s", run_dir.name, "; ".join(why))
        plot_run(run_dir)
    return build_report(run_dir, force=force, compile_pdf=compile_pdf)
