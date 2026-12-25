"""The event data model, in two representations.

`Populations` represents the physical sources of events, and `ZXY` that represents the
events as they exist in a ML pipeline. Interconversion is not lossless. Converting `ZXY`
to populations discards ordering information. Converting `Populations` to `ZXY` is
lossless. Weight vectors are indexed to `Populations` so nothing should round-trip.

The various event dataclasses take `eq=False` because they hold arrays: a generated
`__eq__` compares fields with `==` and a generated `__hash__` hashes them. Both
operations raise when called on arrays. They can only be compared for identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Flag, auto
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np

from .constants import STANDARD_PRECISION, TRUTH_SENTINEL

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Self

    from numpy.typing import NDArray

    from ..data import ArrayDataset
    from .types import EventArray


class Split(Flag):
    """Which of the train/val/test splits to draw events from."""

    TRAIN = auto()
    VAL = auto()
    TEST = auto()
    FIT = TRAIN | VAL
    ALL = FIT | TEST


@dataclass(frozen=True, eq=False, slots=True)
class Events:
    """A corresponding pair of particle-level `z` and detector-level `x` events.

    The arrays are row-aligned: row `i` of each is the same event at the two levels.
    """

    z: EventArray
    x: EventArray

    def __post_init__(self) -> None:
        if self.z.shape[0] != self.x.shape[0]:
            raise ValueError(
                f"z has {self.z.shape[0]} rows, x has {self.x.shape[0]}; particle and "
                "detector level arrays must be row-aligned"
            )

    @property
    def dtype(self) -> np.dtype[STANDARD_PRECISION]:
        return self.z.dtype

    def __len__(self) -> int:
        return int(self.z.shape[0])

    @classmethod
    def concatenate(cls, parts: Sequence[Self]) -> Self:
        if not parts:
            raise ValueError("cannot concatenate an empty sequence of events")
        return cls(
            z=np.concatenate([part.z for part in parts], axis=0),
            x=np.concatenate([part.x for part in parts], axis=0),
        )


def _check_event_array(name: str, array: EventArray, /) -> None:
    """The array is at the pinned dtype, 2-D `(events, features)`, and finite."""
    if array.dtype != STANDARD_PRECISION:
        raise ValueError(
            f"{name} is {array.dtype}; events must be {
                np.dtype(dtype=STANDARD_PRECISION)
            }, narrowed where the source builds them"
        )
    if array.ndim != 2:
        raise ValueError(
            f"{name} has shape {array.shape}; events must be 2-D, (events, features), "
            "even with a single feature"
        )
    if not np.all(a=np.isfinite(array)):
        raise ValueError(f"{name} has NaN or infinite values; events must be finite")


@dataclass(frozen=True, eq=False, slots=True)
class Populations:
    """The physics view of a labelled sample.

    Use the constructor when there is a `truth`, and `create` when there is none, e.g.
    real measurement fills `truth` with `deconvolve.coretypes.constants.TRUTH_SENTINEL`,
    so the field itself is always present.

    Attributes:
        mc: Particle-level Generation (`mc.z`) paired per event with the corresponding
            detector-level Simulation (`mc.x`). The pairing encodes the response matrix.
        data: Natural measurement.
        truth: Particle-level answer key. Only for closure tests. A real measurement has
            no such array. No network ever sees it.
    """

    mc: Events
    data: EventArray
    truth: EventArray

    def __post_init__(self) -> None:
        arrays: dict[str, EventArray] = {
            "mc.z": self.mc.z,
            "mc.x": self.mc.x,
            "data": self.data,
            "truth": self.truth,
        }
        # Early runtime check for invalid arrays.
        for name, array in arrays.items():
            _check_event_array(name, array)
        self._check_alignment(arrays)

    def _check_alignment(self, arrays: dict[str, EventArray], /) -> None:
        """The four arrays describe the same observables and nature events."""
        for name, array, reference in (
            ("truth", self.truth, "mc.z"),
            ("data", self.data, "mc.x"),
        ):
            if array.shape[1] != arrays[reference].shape[1]:
                raise ValueError(
                    f"{name} has {array.shape[1]} features; {reference} has "
                    f"{arrays[reference].shape[1]} features for the same observables"
                )
        if self.data.shape[0] != self.truth.shape[0]:
            raise ValueError(
                f"data has {self.data.shape[0]} rows; truth has {self.truth.shape[0]}; "
                "both describe the same nature events"
            )
        if len(self.mc) == 0 or self.data.shape[0] == 0:
            raise ValueError(
                f"populations must be nonempty, got {self.data.shape[0]} nature and "
                f"{len(self.mc)} MC events"
            )

    @classmethod
    def create(
        cls,
        mc: Events,
        data: EventArray,
        truth: EventArray | None = None,
    ) -> Self:
        """Build a sample, filling `truth` with `TRUTH_SENTINEL` if there is none.

        A real measurement has no truth. Filling the field rather than dropping it keeps
        one type for both cases, and keeps the sample trainable: the nature rows of `z`
        are `truth`, so they reach the generator, and `normalize_weights` can annihilate
        them. See `deconvolve.coretypes.constants.TRUTH_SENTINEL` for why not NaN.

        `truth` takes its columns from `mc.z` and its rows from `data`.
        """
        return cls(
            mc=mc,
            data=data,
            truth=truth
            if truth is not None
            else np.full(
                shape=(data.shape[0], *mc.z.shape[1:]),
                fill_value=TRUTH_SENTINEL,
                dtype=mc.z.dtype,
            ),
        )

    @property
    def has_truth(self) -> bool:
        """Whether the sample has a particle-level answer key.

        `False` if `truth` is populated with `TRUTH_SENTINEL`. Any metric computed
        against a sentinel `truth` is meaningless but finite, so unfolding code that
        scores against the particle level has to ask rather than wait to be told.
        """
        return not np.all(a=self.truth == TRUTH_SENTINEL)

    def require_truth(self) -> EventArray:
        """Return `truth`, or raise `ValueError` if there is none.

        Scoring against the sentinel yields a finite, meaningless number
        instead of an obvious failure, so the particle-level comparisons ask
        for the answer key through here rather than reading the field.
        """
        if not self.has_truth:
            raise ValueError(
                "this sample has no particle-level truth to score against: it "
                "was built without one, so `truth` is the sentinel stand-in"
            )
        return self.truth

    def interleave(self) -> ZXY:
        """Stack into the labelled transport form, nature rows first.

        The resulting row order is an artifact of stacking rather than
        anything meaningful, so callers shuffle before splitting.
        """
        return ZXY(
            Events(
                z=np.concatenate([self.truth, self.mc.z], axis=0),
                x=np.concatenate([self.data, self.mc.x], axis=0),
            ),
            y=np.concatenate(
                [
                    np.ones(self.data.shape[0], dtype=np.ubyte),
                    np.zeros(shape=len(self.mc), dtype=np.ubyte),
                ]
            ),
        )


@dataclass(frozen=True, eq=False, slots=True)
class ZXY:
    """Events labelled by provenance: `y = 1` for nature, `y = 0` for MC.

    The form in which they get shuffled, split, batched and trained on.
    `partition` converts to the physics form, `Populations.interleave` back.
    """

    events: Events
    y: NDArray[np.ubyte]

    def __post_init__(self) -> None:
        if self.y.ndim != 1 or self.y.shape[0] != len(self.events):
            raise ValueError(
                f"y has shape {self.y.shape}; expected one label per event in a "
                f"one-dimensional array of length {len(self.events)}"
            )
        bad_labels: NDArray[np.bool_] = cast(
            typ="NDArray[np.bool_]", val=(self.y != 0) & (self.y != 1)
        )
        if np.any(a=bad_labels):
            raise ValueError("labels must be zero (MC) or one (nature)")

    def __len__(self) -> int:
        return int(self.y.shape[0])

    @property
    def z(self) -> EventArray:
        return self.events.z

    @property
    def x(self) -> EventArray:
        return self.events.x

    @property
    def dtype(self) -> np.dtype[STANDARD_PRECISION]:
        return self.events.dtype

    @classmethod
    def concatenate(cls, parts: Sequence[Self]) -> Self:
        if not parts:
            raise ValueError("cannot concatenate an empty sequence of labelled events")
        return cls(
            events=Events.concatenate(parts=[part.events for part in parts]),
            y=np.concatenate([part.y for part in parts], axis=0),
        )

    def partition(self) -> Populations:
        """Separate the labelled events into the four physics populations."""
        mc: NDArray[np.bool] = self.y == 0
        nature: NDArray[np.bool] = ~mc
        return Populations(
            mc=Events(self.events.z[mc], self.events.x[mc]),
            data=self.events.x[nature],
            truth=self.events.z[nature],
        )


class DatasetSplits(NamedTuple):
    train: ArrayDataset
    val: ArrayDataset
    test: ArrayDataset

    def select(self, which: Split = Split.ALL, /) -> ZXY:
        """Concatenate the requested splits into one labelled sample.

        The split a row came from is not recorded on the result: it is a
        property of the query, not of the events, and nothing downstream of
        this call can act on it.
        """
        chosen: list[ZXY] = [
            split.as_arrays()
            for flag, split in (
                (Split.TRAIN, self.train),
                (Split.VAL, self.val),
                (Split.TEST, self.test),
            )
            if flag in which
        ]
        if not chosen:
            raise ValueError("select needs at least one split")
        return ZXY.concatenate(parts=chosen)
