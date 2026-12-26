"""Reporting shared by the benchmarks that score one set of weights."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from deconvolve.coretypes import EXTENDED_PRECISION
from deconvolve.evaluation.metrics import DeviceSamples, improvement, wd_per_dim

if TYPE_CHECKING:
    from logging import Logger

    from deconvolve.coretypes import EventArray


def report_level(
    name: str,
    reference: EventArray,
    comparison: EventArray,
    weights: EventArray,
    variables: tuple[str, ...],
    /,
    *,
    log: Logger,
) -> float:
    """Log each variable's Wasserstein distance before and after weighting.

    Returns:
        The mean improvement over the variables, in percent.
    """
    samples = DeviceSamples.from_host(ref=reference, comp=comparison, weights=weights)
    before = wd_per_dim(samples.unweighted())
    after = wd_per_dim(samples)
    percentages = np.fromiter(
        (improvement(before[i], after[i]) for i in range(len(before))),
        dtype=EXTENDED_PRECISION,
        count=len(before),
    )
    log.info("  %s level", name)
    for i, var in enumerate(variables):
        log.info(
            "    %-6s W %.5f -> %.5f  (%+.1f%%)",
            var,
            before[i],
            after[i],
            percentages[i],
        )
    mean = float(np.mean(percentages))
    log.info("    %-6s %+.1f%%", "mean", mean)
    return mean
