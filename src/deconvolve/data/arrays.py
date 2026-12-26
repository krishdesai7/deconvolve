"""Events as plain arrays in physical units, wherever they came from.

The jets, the Gaussian toys and a user's own arrays all pass through
`RawEvents`, so they are standardized and split by the same code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np

from ..coretypes import STANDARD_PRECISION, Events, Populations

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from numpy.typing import NDArray

    from ..coretypes import EventArray


type Scale = tuple[tuple[STANDARD_PRECISION, STANDARD_PRECISION], ...]
"""Each column's `(mu, sigma)`: `physical = standardized * sigma + mu`."""


class RawEvents(NamedTuple):
    """The four samples of an unfolding problem, 2-D and in physical units.

    Attributes:
        z_gen: Simulated events at particle level.
        x_sim: The same events at detector level, row for row.
        x_data: The measurement.
        z_truth: The measurement's particle-level answer key, if there is one.
            No network may see it.
    """

    z_gen: EventArray
    x_sim: EventArray
    x_data: EventArray
    z_truth: EventArray | None

    def populations(self) -> Populations:
        """The same events as the physics view the splits are cut from."""
        return Populations.create(
            mc=Events(z=self.z_gen, x=self.x_sim),
            data=self.x_data,
            truth=self.z_truth,
        )


def _plural(count: int, noun: str, /) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _narrow(name: str, values: object, /) -> EventArray:
    """A private 2-D copy of `values` at the package's precision."""
    if isinstance(values, np.ma.MaskedArray):
        raise ValueError(  # ruff: ignore[type-check-without-type-error]
            f"{name} is a masked array, and the mask would be lost; drop the "
            "masked events first"
        )
    array: NDArray[np.generic] = np.asarray(a=values)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must hold real numbers, not {array.dtype}")
    if array.ndim == 1:
        array = array[:, np.newaxis]
    if array.ndim != 2:
        raise ValueError(
            f"{name} has {_plural(array.ndim, 'dimension')}; expected "
            "(events, features), or one dimension for a single feature"
        )
    if 0 in array.shape:
        raise ValueError(f"{name} has no events: its shape is {array.shape}")
    # Overflow is reported below, with the rows it affects.
    with np.errstate(over="ignore"):
        narrowed: EventArray = np.array(
            object=array, dtype=STANDARD_PRECISION, order="C", copy=True
        )
    bad: int = int(np.count_nonzero(~np.isfinite(narrowed).all(axis=1)))
    if bad:
        raise ValueError(
            f"{name} has NaN or infinite values in {_plural(bad, 'row')} "
            f"(as {np.dtype(STANDARD_PRECISION)}); remove those events first"
        )
    return narrowed


def _column_names(values: object, /) -> tuple[str, ...] | None:
    """A DataFrame's column names, or `None` for anything without them."""
    columns: Iterable[object] | None = getattr(values, "columns", None)
    return None if columns is None else tuple(str(object=c) for c in columns)


def _check_column_order(
    reference: tuple[str, ...], others: dict[str, object], /
) -> None:
    for name, values in others.items():
        names: tuple[str, ...] | None = _column_names(values)
        if names is None or names == reference:
            continue
        if set(names) == set(reference):
            raise ValueError(
                f"{name} has the same columns as z_gen in a different order: "
                f"{list(names)}, not {list(reference)}"
            )


def _check_shapes(raw: RawEvents, /) -> None:
    pairs: list[tuple[str, EventArray, str, EventArray]] = [
        ("z_gen", raw.z_gen, "x_sim", raw.x_sim)
    ]
    others: list[tuple[str, EventArray]] = [
        ("x_sim", raw.x_sim),
        ("x_data", raw.x_data),
    ]
    if raw.z_truth is not None:
        pairs.append(("x_data", raw.x_data, "z_truth", raw.z_truth))
        others.append(("z_truth", raw.z_truth))
    dim: int = raw.z_gen.shape[1]
    for name, array in others:
        if array.shape[1] != dim:
            raise ValueError(
                f"{name} has {_plural(array.shape[1], 'feature')} and z_gen has "
                f"{dim}; both levels must describe the same observables, column "
                "for column"
            )
    for first, a, second, b in pairs:
        if len(a) != len(b):
            raise ValueError(
                f"{first} has {len(a)} rows and {second} has {len(b)}; row i of "
                "each must be the same event"
            )


def _resolve_names(
    given: Sequence[str] | None, z_gen: object, dim: int, /
) -> tuple[str, ...]:
    if isinstance(given, str):
        raise ValueError(  # ruff: ignore[type-check-without-type-error]
            f"variables must be a list of names, not the string {given!r}"
        )
    names: tuple[str, ...] = (
        tuple(given)
        if given is not None
        else _column_names(z_gen) or tuple(f"dim_{i}" for i in range(dim))
    )
    if len(names) != dim:
        raise ValueError(
            f"variables has {_plural(len(names), 'name')} for {_plural(dim, 'feature')}"
        )
    if len(set(names)) != len(names):
        raise ValueError(f"variables contains duplicates: {list(names)}")
    if not all(names):
        raise ValueError("variables contains an empty name")
    return names


def coerce_events(
    z_gen: object,
    x_sim: object,
    x_data: object,
    z_truth: object | None = None,
    variables: Sequence[str] | None = None,
) -> tuple[RawEvents, tuple[str, ...]]:
    """Copy anything array-like into `RawEvents`, and name its columns.

    The names are `variables` if given, else `z_gen`'s DataFrame columns, else
    `dim_0`, `dim_1` and so on.

    Raises:
        ValueError: The arrays cannot describe one unfolding problem. The
            message names the argument at fault.
    """
    raw = RawEvents(
        z_gen=_narrow("z_gen", z_gen),
        x_sim=_narrow("x_sim", x_sim),
        x_data=_narrow("x_data", x_data),
        z_truth=None if z_truth is None else _narrow("z_truth", z_truth),
    )
    _check_shapes(raw)
    names: tuple[str, ...] = _resolve_names(variables, z_gen, raw.z_gen.shape[1])
    columns: tuple[str, ...] | None = _column_names(z_gen)
    if columns is not None:
        _check_column_order(
            columns, {"x_sim": x_sim, "x_data": x_data, "z_truth": z_truth}
        )
    for i, name in enumerate(iterable=names):
        column: EventArray = raw.z_gen[:, i]
        if column.min() == column.max():
            raise ValueError(
                f"z_gen's column {name!r} is constant at the package's precision "
                f"({np.dtype(STANDARD_PRECISION)}), so it cannot be standardized; "
                "drop it, or subtract a large offset first"
            )
    return raw, names


def standardize(raw: RawEvents, /) -> tuple[RawEvents, Scale]:
    """Shift and scale every column, at every level, by `z_gen`'s statistics.

    Only the MC decides the scale, so nothing about the measurement or its
    truth leaks into what the networks see.
    """
    scale: list[tuple[STANDARD_PRECISION, STANDARD_PRECISION]] = []
    scaled: list[EventArray | None] = [
        None if array is None else np.empty_like(array) for array in raw
    ]
    for i in range(raw.z_gen.shape[1]):
        # One column at a time: `mean(axis=0)` adds in a different order, and
        # would move every result.
        column: EventArray = raw.z_gen[:, i]
        mu: STANDARD_PRECISION = column.mean()
        sigma: STANDARD_PRECISION = column.std()
        scale.append((mu, sigma))
        for source, target in zip(raw, scaled, strict=True):
            if source is not None and target is not None:
                target[:, i] = (source[:, i] - mu) / sigma
    return RawEvents(*cast(typ="list[EventArray]", val=scaled)), tuple(scale)


def standardize_like(
    values: object, variables: tuple[str, ...], scale: Scale, /
) -> EventArray:
    """Take more events in physical units to where a run's networks see them.

    Raises:
        ValueError: `values` does not have the run's features in its order.
    """
    array: EventArray = _narrow("z", values)
    if array.shape[1] != len(scale):
        raise ValueError(
            f"z has {_plural(array.shape[1], 'feature')} and this run has "
            f"{len(scale)}; give one row per event, even for a single event"
        )
    _check_column_order(variables, {"z": values})
    for i, (mu, sigma) in enumerate(iterable=scale):
        array[:, i] = (array[:, i] - mu) / sigma
    return array
