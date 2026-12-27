"""CLI choice enums.

`DatasetName` names an option `deconvolve.data` implements, and `LogLevel` one that
`deconvolve.instrumentation.logging_config` implements.
"""

from __future__ import annotations

from enum import StrEnum, auto


class LogLevel(StrEnum):
    debug = auto()
    info = auto()
    warning = auto()
    error = auto()
    critical = auto()


class DatasetName(StrEnum):
    """Where a run's events come from.

    `arrays` is a user's own, given to `deconvolve.unfold` and stored with the
    run. The other two can be generated, so only they can be asked for by name.
    """

    gaussian = auto()
    jets = auto()
    arrays = auto()


class Objective(StrEnum):
    """The divergence the adversarial game minimizes at detector-level.

    `bce` is the weighted BCE against a sigmoid discriminator: Jensen-Shannon at optimum
    `wasserstein` is the Kantorovich-Rubinstein dual against an unbounded, gradient-
    penalized critic: Wasserstein-1 at optimum. Either way `g` only reweights, so the
    critic's input gradient never reaches `g`.
    """

    bce = auto()
    wasserstein = auto()


class Resample(StrEnum):
    """Bootstrap resamples for uncertainties.

    `both` gives the combined statistical uncertainty. `data` and `mc` resample one side
    and leave the other as collected, so separate designs can report the nature and
    simulation statistics separately, as analyses often quote them.
    """

    both = auto()
    data = auto()
    mc = auto()
