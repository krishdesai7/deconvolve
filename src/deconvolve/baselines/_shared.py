"""What the baselines share: their events, and when to skip a finished run.

A baseline attempts the same task Deconvolve does, so it rebuilds the same run's
dataset. IBU and OmniFold both load it here, so neither is fitted on test events.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from ..coretypes import Split, UnfoldingPopulations
from ..evaluation import warn_if_no_joint
from ..evaluation.runs import load_splits

if TYPE_CHECKING:
    from logging import Logger
    from pathlib import Path
    from typing import Any

    from ..coretypes import DatasetSplits, RunConfig


def split_populations(splits: DatasetSplits, /) -> UnfoldingPopulations:
    """What a baseline fits on and is scored on.

    `fit` is `Split.FIT`, never `Split.ALL`: Deconvolve's weights cannot depend on
    the test split, so a baseline fitted on it would be compared unfairly.
    """
    return UnfoldingPopulations(
        fit=splits.select(Split.FIT).partition(),
        test=splits.select(Split.TEST).partition(),
    )


def load_populations(config: RunConfig, run_dir: Path) -> UnfoldingPopulations:
    """Rebuild a run's dataset as `split_populations` divides it."""
    return split_populations(load_splits(config=config, run_dir=run_dir))


def cached_metrics(
    run_dir: Path, metrics_path: Path, companion: Path, /, *, force: bool, log: Logger
) -> dict[str, Any] | None:
    """The metrics an earlier pass saved, or None if the baseline has to run.

    `companion` is the other file that pass writes. Both have to exist: metrics
    without it are a miss, so an interrupted pass is redone rather than trusted.
    """
    finished: bool = metrics_path.exists() and companion.exists()
    if force or not finished:
        return None
    log.info("%s: %s exists, skipping (use --force)", run_dir.name, metrics_path.name)
    existing: dict[str, Any] = json.loads(s=metrics_path.read_text(encoding="utf-8"))
    warn_if_no_joint(run_dir.name, metrics_path.name, existing)
    return existing
