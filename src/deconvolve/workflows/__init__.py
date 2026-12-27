"""The orchestration behind `deconvolve train`, `plot`, `report` and `leakage-check`.

These live apart from `training` and `evaluation` because they need both.
Dependencies point one way: `workflows` imports `training`, `evaluation`,
`baselines` and `reporting`, and none of those import `workflows`. Putting
either module inside `training/` or `evaluation/` instead would make one of
those packages import the other's sibling, closing a cycle.

`run`, `plot_runs`, `report_run` and `run_leakage_check` are re-exported here, so
`from deconvolve.workflows import run` works without knowing which submodule
it lives in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import fitting, leakage, plot, report, train
from .leakage import run_leakage_check
from .plot import plot_runs
from .report import report_run
from .train import run

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Final

__all__: Final[Sequence[str]] = (
    "fitting",
    "leakage",
    "plot",
    "plot_runs",
    "report",
    "report_run",
    "run",
    "run_leakage_check",
    "train",
)
