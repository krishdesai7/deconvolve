"""Samples to try `deconvolve.unfold` on, in the form it takes them.

```python
result = dcv.unfold(**dcv.datasets.gaussian(n_samples=20_000), n_epochs=20)
```
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np

from ..coretypes import JET_OBS, SUBSTRUCTURE_VARIABLES, GaussianConfig
from ..data import (
    DeconvolveDataset,
    load_jet_events,
    parse_gaussian_config,
    sigma_to_covariance,
)
from ..instrumentation import session

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Final

    from ..coretypes import EventArray, Observable
    from ..data import RawEvents

__all__: Final = ("JET_OBSERVABLES", "EventArrays", "gaussian", "jets")

JET_OBSERVABLES: Final[Mapping[str, Observable]] = JET_OBS
"""How the jet observables are presented, for `plot`, `save` and `report`."""


class EventArrays(TypedDict):
    """The arguments of `unfold` that describe the events."""

    z_gen: EventArray
    x_sim: EventArray
    x_data: EventArray
    z_truth: EventArray | None
    variables: list[str]


def _event_arrays(raw: RawEvents, variables: Sequence[str], /) -> EventArrays:
    return EventArrays(
        z_gen=raw.z_gen,
        x_sim=raw.x_sim,
        x_data=raw.x_data,
        z_truth=raw.z_truth,
        variables=list(variables),
    )


def _quickstart() -> GaussianConfig:
    """The toy in `params/1d_default.yaml`, which an installed package lacks."""
    return GaussianConfig(
        dim=1,
        mu_gen=np.array([0.5]),
        mu_true=np.array([0.0]),
        cov_gen=sigma_to_covariance(0.9, 1),
        cov_true=sigma_to_covariance(1.0, 1),
        cov_detector=sigma_to_covariance(0.5, 1),
    )


def gaussian(
    config: str | Path | None = None,
    *,
    n_samples: int = 500_000,
    mc_ratio: float = 1.0,
    seed: int = 42,
) -> EventArrays:
    """Draw a Gaussian toy, whose truth is known.

    The events are those `deconvolve train` draws, but the weights will differ a
    little from its own: it trains on them as they are, and `unfold`
    standardizes everything it is given.

    Args:
        config: A YAML file with the means and widths, such as those in
            `params/`. By default one observable: the simulation has mean 0.5
            and width 0.9, the truth mean 0 and width 1, and the detector smears
            both by 0.5.
        n_samples: The number of data events.
        mc_ratio: MC events for each data event.
        seed: Decides the events, as `--data-seed` does.
    """
    params: GaussianConfig = (
        _quickstart()
        if config is None
        else parse_gaussian_config(Path(config).expanduser())
    )
    with session():
        raw: RawEvents = DeconvolveDataset(seed=seed).gaussian_events(
            params, n_samples, mc_ratio
        )
    return _event_arrays(raw, [f"dim_{i}" for i in range(params.dim)])


def jets(
    variables: Sequence[str] | None = None,
    *,
    n_samples: int = 500_000,
    mc_ratio: float = 1.0,
) -> EventArrays:
    """Load the jet substructure sample, in physical units.

    Downloads it from Zenodo the first time. Give `JET_OBSERVABLES` to `plot`,
    `save` or `report` for the jets' own titles, symbols and axis ranges.

    Args:
        variables: Which observables, and in which order. All twelve by default.
        n_samples: The number of data events.
        mc_ratio: MC events for each data event.

    Raises:
        ValueError: There is no such observable, or there are not that many
            events.
    """
    names: Sequence[str] = SUBSTRUCTURE_VARIABLES if variables is None else variables
    with session():
        raw: RawEvents = load_jet_events(n_samples, variables=names, mc_ratio=mc_ratio)
    return _event_arrays(raw, names)
