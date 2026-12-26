# Pyrefly checks the array shapes here; ty cannot parse them.
# ty: ignore[invalid-type-form]
"""Device-resident training data, the third form alongside `Populations`/`ZXY`.

`Populations` is the physics form and `ZXY` the transport form; both are host
NumPy, because they feed Matplotlib, npz I/O and the IBU baseline. This module
is the training form: `DeviceSplits.from_splits` is the single host-to-device
transfer of a run, and after it no batch crosses the boundary again.

All three forms live under `deconvolve.data` because they are all the dataset,
just at different points in its trip to the accelerator. Both splits are laid
out for a single fused XLA program: the train split stays flat and is gathered
by index inside a `lax.scan`, so XLA fuses the gather into the first `Dense`;
the eval splits are pre-batched with a mask, so evaluation scans with no
gather at all and still sees every event exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from ..coretypes import STANDARD_PRECISION

if TYPE_CHECKING:
    from typing import Any, Final, Self

    from jax import Array
    from shape_extensions import IntVar

    from ..coretypes import ZXY, DatasetSplits, EventArray

DEFAULT_EVAL_BATCH_SIZE: Final[int] = 8192
"""Evaluation batch size.

Evaluation is forward-only and its batching is not part of the training
contract, so it uses a wider batch than training to keep the scan short.
"""

# This module is the one host->device seam of a run, which makes it the one
# place where the dtype pin is worth enforcing rather than merely annotating.
# `STANDARD_PRECISION` is otherwise an author-time contract that the data sources
# honour by narrowing; a further caller building `Populations` out of raw
# float64 is not something the checkers would catch, and JAX truncates the
# arrays here regardless -- loudly for the ones that name a dtype, silently for
# the ones that do not. Naming it makes the truncation the intent.


@partial(jax.tree_util.register_dataclass, data_fields=["z", "x", "y"], meta_fields=[])
@dataclass(frozen=True, eq=False, slots=True)
class TrainSplit[N: IntVar, D: IntVar]:
    """A flat, device-resident split, gathered by index inside the scan.

    Labels are promoted from `np.ubyte` to the compute dtype once, here, rather
    than in every `1 - y` inside the trace.
    """

    z: Array[[N, D]]
    x: Array[[N, D]]
    y: Array[[N]]

    @property
    def n(self) -> int:
        return self.z.shape[0]

    @classmethod
    def from_zxy(cls, data: ZXY, /) -> Self:
        return cls(
            z=jnp.asarray(data.z, dtype=STANDARD_PRECISION),
            x=jnp.asarray(data.x, dtype=STANDARD_PRECISION),
            y=jnp.asarray(data.y, dtype=STANDARD_PRECISION),
        )


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["z", "x", "y", "mask"],
    meta_fields=[],
)
@dataclass(frozen=True, eq=False, slots=True)
class EvalSplit[NB: IntVar, B: IntVar, D: IntVar]:
    """A pre-batched device-resident split; padding rows carry `mask == 0`."""

    z: Array[[NB, B, D]]
    x: Array[[NB, B, D]]
    y: Array[[NB, B]]
    mask: Array[[NB, B]]

    @property
    def n_batches(self) -> int:
        return self.z.shape[0]

    @classmethod
    def from_zxy(cls, data: ZXY, /, *, batch_size: int) -> Self:
        n: int = len(data)
        size: int = min(batch_size, n)
        n_batches: int = -(-n // size)
        pad: int = n_batches * size - n
        dim: int = data.z.shape[1]

        def _pad2d(arr: EventArray) -> Array[[NB, B, D]]:
            # Edge padding repeats a real row; `mask` keeps it out of every
            # sum, so the value only has to be finite.
            flat: Array[[NB * B, D]] = jnp.pad(  # ty: ignore[unsupported-operator]
                array=jnp.asarray(a=arr, dtype=STANDARD_PRECISION),
                pad_width=((0, pad), (0, 0)),
                mode="edge",
            )
            return flat.reshape(n_batches, size, dim)

        y: Array[[NB * B]] = jnp.pad(  # ty: ignore[unsupported-operator]
            array=jnp.asarray(a=data.y, dtype=STANDARD_PRECISION),
            pad_width=(0, pad),
            mode="edge",
        )
        mask: Array[[NB * B]] = jnp.concatenate(  # ty: ignore[unsupported-operator]
            arrays=[
                jnp.ones(shape=n, dtype=STANDARD_PRECISION),
                jnp.zeros(shape=pad, dtype=STANDARD_PRECISION),
            ]
        )
        return cls(
            z=_pad2d(arr=data.z),
            x=_pad2d(arr=data.x),
            y=y.reshape(n_batches, size),
            mask=mask.reshape(n_batches, size),
        )


class DeviceSplits[D: IntVar](NamedTuple):
    """The whole dataset on device, plus the seed that drives batch order."""

    # All splits share the feature dimension. Each eval split clamps its own batch size.
    train: TrainSplit[Any, D]
    val: EvalSplit[Any, Any, D]
    test: EvalSplit[Any, Any, D]
    data_seed: int

    @classmethod
    def from_splits(
        cls,
        splits: DatasetSplits,
        /,
        *,
        eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    ) -> Self:
        """Move a host `DatasetSplits` to device. The one H2D transfer.

        The train split stays flat: its batching is decided per epoch by
        `train_indices`.
        """
        return cls(
            train=TrainSplit.from_zxy(splits.train.as_arrays()),
            val=EvalSplit.from_zxy(splits.val.as_arrays(), batch_size=eval_batch_size),
            test=EvalSplit.from_zxy(
                splits.test.as_arrays(), batch_size=eval_batch_size
            ),
            data_seed=splits.train.seed,
        )


def grouping(n: int, batch_size: int, n_disc_steps: int) -> tuple[int, int]:
    """Split one pass over `n` events into `(groups, disc steps per group)`.

    `n_disc_steps` is clamped to the number of whole batches available. A split
    too small to fill one group still trains -- it becomes a single group with
    every batch in it, and one generator update.
    """
    n_batches: int = n // batch_size
    if n_batches < 1:
        raise ValueError(
            f"{n} events do not fill a single batch of {batch_size}; "
            "lower batch_size or use more events"
        )
    per_group: int = min(n_disc_steps, n_batches)
    return n_batches // per_group, per_group


def train_indices(
    key: Array[[]], n: int, batch_size: int, n_disc_steps: int
) -> Array[[int, int, int]]:
    """One epoch's batch order with shape `(groups, steps per group, batch size)`.

    Each group is `n_disc_steps` discriminator batches; the generator updates
    once per group, on the group's first batch. The tail that does not fill a
    whole group is dropped. Because the permutation is redrawn every epoch, it
    is a different random tail each pass.
    """
    groups, per_group = grouping(n, batch_size, n_disc_steps)
    keep: int = groups * per_group * batch_size
    order: Array[[int]] = jax.random.permutation(key, x=n)
    return order[:keep].reshape(groups, per_group, batch_size)


def gather[N: IntVar, D: IntVar, B: IntVar](
    split: TrainSplit[N, D], idx: Array[[B]], /
) -> tuple[Array[[B, D]], Array[[B, D]], Array[[B]]]:
    """Pull one batch out of the flat split, fused into the first matmul.

    Returns:
        The batch's particle-level features, detector-level features and
        labels.
    """
    return (
        jnp.take(a=split.z, indices=idx, axis=0),
        jnp.take(a=split.x, indices=idx, axis=0),
        jnp.take(a=split.y, indices=idx, axis=0),
    )
