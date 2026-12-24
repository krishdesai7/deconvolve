"""Baseline code shared across unfolding methods.

Reading a run's config, rebuilding its populations, and scoring the resulting weights
with the same metrics Deconvolve is scored by.

A baseline attempts the same task Deconvolve does. It generates weights that reweight
Generation, using only the relationship between Data and Simulation, so it needs the
same run config, the same event populations, and the same metric record.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..coretypes import RunConfig, Split, UnfoldingPopulations
from ..evaluation.evaluate import (
    DeviceSamples,
    _load_splits,
    _metric_entry,
    _metrics_per_dim,
    joint_entry,
)

if TYPE_CHECKING:
    from ..coretypes import (
        DatasetSplits,
        EventArray,
        JointMetricRecord,
        MetricRecord,
        Populations,
    )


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


def evaluate_dimension(
    reference: EventArray,
    comparison: EventArray,
    weights: EventArray,
) -> MetricRecord:
    """Score one dimension before and after reweighting `comparison`."""
    after: DeviceSamples = DeviceSamples.from_host(reference, comparison, weights)
    return _metric_entry(
        before=_metrics_per_dim(samples=after.unweighted()),
        after=_metrics_per_dim(samples=after),
        index=0,
    )


def evaluate_joint(
    test: Populations, weights: EventArray
) -> dict[str, JointMetricRecord]:
    """Both levels' joint (sliced Wasserstein) records, for `JOINT_METRICS_KEY`.

    `weights` is one weight per test event, applied to every observable at
    once -- the joint distribution a method actually produces, which is the
    thing the per-dimension scores cannot see.
    """
    return {
        "detector": joint_entry(
            samples=DeviceSamples.from_host(test.data, test.mc.x, weights)
        ),
        "particle": joint_entry(
            samples=DeviceSamples.from_host(test.require_truth(), test.mc.z, weights)
        ),
    }
