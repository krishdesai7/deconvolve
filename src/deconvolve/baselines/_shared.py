"""The events every baseline is fitted on and scored on.

A baseline attempts the same task Deconvolve does, so it rebuilds the same run's
dataset. IBU and OmniFold both load it here, so neither is fitted on test events.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..coretypes import Split, UnfoldingPopulations
from ..evaluation.evaluate import _load_splits

if TYPE_CHECKING:
    from ..coretypes import DatasetSplits, RunConfig


def load_populations(config: RunConfig) -> UnfoldingPopulations:
    """Rebuild the run's dataset as what a baseline fits on and is scored on.

    `fit` is `Split.FIT`, never `Split.ALL`: Deconvolve's weights cannot depend on
    the test split, so a baseline fitted on it would be compared unfairly.
    """
    splits: DatasetSplits = _load_splits(config=config)
    return UnfoldingPopulations(
        fit=splits.select(Split.FIT).partition(),
        test=splits.select(Split.TEST).partition(),
    )
