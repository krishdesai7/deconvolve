"""Reporting shared by the benchmarks that score one set of weights."""

from __future__ import annotations

from itertools import starmap
from typing import TYPE_CHECKING

import numpy as np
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
    before: list[float] = wd_per_dim(samples.unweighted()).tolist()
    after: list[float] = wd_per_dim(samples).tolist()
    log.info("  %s level", name)
    for i, var in enumerate(variables):
        log.info(
            "    %-6s W %.5f -> %.5f  (%+.1f%%)",
            var,
            before[i],
            after[i],
            improvement(before[i], after[i]),
        )
    mean = float(np.mean(list(starmap(improvement, zip(before, after, strict=True)))))
    log.info("    %-6s %+.1f%%", "mean", mean)
    return mean
