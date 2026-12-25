"""What a training run carries, returns and saves.

`TrainState` and `RunCarry` live inside the trace; `EpochParams` and
`TrainResult` are what comes out of it. `initial_state` and `restore` are the two
crossings between the Keras models and the JAX pytrees.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from ..coretypes import artifacts_dir

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Final

    from jaxtyping import PRNGKeyArray

    from ..coretypes import (
        DeconvolveModel,
        EventArray,
        KerasVariable,
        StatelessOptimizer,
        Variables,
    )


class EpochParams(NamedTuple):
    """Every epoch's model parameters, stacked on a leading epoch axis.

    Both networks, not just `g`: nothing currently reads
    `discriminator.keras`, but an artifact directory whose two models come
    from different epochs is a trap. The non-trainable lists are empty for
    these Dense-only architectures, and are carried anyway so the day someone
    adds BatchNorm this stays correct rather than silently wrong.
    """

    g_trainable: Variables
    g_non_trainable: Variables
    d_trainable: Variables
    d_non_trainable: Variables


class TrainResult(NamedTuple):
    """What a training run returns, unpacked as `(g, d, history, seed, ...)`.

    The fields after `seed` are defaulted so `TrainResult` stays constructible
    from a stub.

    Attributes:
        history: `train_d`, `train_g`, `val_d` (the three `lax.scan` columns)
            plus `val_mmd` and `val_ess` (host additions computed from the
            retained per-epoch parameters, once the scan is done).
        seed: The weight-initialization seed actually used.
        best_epoch: Which epoch's parameters were restored: the argmin of
            `history["val_mmd"]`. Two criteria can select checkpoints tens of
            epochs apart on one run, so a sweep that does not record this
            cannot tell an effect of the hyperparameter from an effect of
            where selection happened to land.
        params: Every epoch's parameters, stacked on a leading epoch axis --
            what makes host-side selection possible at all.
        mmd_test: The honest number: the weighted MMD at `best_epoch`,
            recomputed on a held-out test subsample rather than read off the
            validation curve selection minimized.
        sigmas: The RBF bandwidths `bandwidths()` chose from the validation
            subsample, reused for the test-side cache so both numbers share
            one kernel.
    """

    g: DeconvolveModel
    d: DeconvolveModel
    history: dict[str, list[float]]
    seed: int
    best_epoch: int = -1
    params: EpochParams = EpochParams(
        g_trainable=[], g_non_trainable=[], d_trainable=[], d_non_trainable=[]
    )
    mmd_test: float | None = None
    sigmas: tuple[float, ...] = ()


class TrainState(NamedTuple):
    """All mutable training state, as a JAX pytree.

    Held outside the `keras.Model`s so jitted steps stay pure and no
    host/device sync happens between steps.
    """

    g_trainable: Variables
    g_non_trainable: Variables
    d_trainable: Variables
    d_non_trainable: Variables
    opt_g: Variables
    opt_d: Variables


class RunCarry(NamedTuple):
    """What crosses an epoch boundary in the `lax.scan` over epochs.

    Everything else -- the per-epoch `(train_d, train_g, val_d)` row and the
    full `EpochParams` -- is a `scan` output, not carried state.

    Attributes:
        key: The random key, split once per epoch.
    """

    state: TrainState
    key: PRNGKeyArray


PARAMS_FILE: Final[str] = "params.npz"


def save_params(run_dir: Path, params: EpochParams, /) -> Path:
    """Write every epoch's parameters beside the run's other artifacts.

    Without this, `EpochParams` dies with the process that produced it and any
    question about an epoch other than the selected one costs a full retrain.
    A different selection criterion then becomes a re-read rather than a
    rerun, which is why `scan` emits the stack.

    ~27 MB for 100 epochs of both networks at 3x128, uncompressed for the same
    reason the dataset caches are: these are incompressible floats.
    """
    flat: dict[str, EventArray] = {
        f"{field}:{i}": np.asarray(a)
        for field, arrays in params._asdict().items()
        for i, a in enumerate(iterable=arrays)
    }
    path: Path = artifacts_dir(run_dir) / PARAMS_FILE
    # `allow_pickle` is explicit for the reason given in `deconvolve.baselines.ibu`.
    np.savez(file=path, allow_pickle=False, **flat)
    return path


def load_params(run_dir: Path, /) -> EpochParams:
    """Read back what `save_params` wrote, in field order.

    Keys carry their list index rather than relying on npz ordering, because
    the lists are positional -- Keras hands variables back to
    `stateless_call` in the order it gave them out, and a permuted list is a
    silently wrong model rather than an error.
    """
    with np.load(file=artifacts_dir(run_dir) / PARAMS_FILE) as f:
        keys: list[str] = list(f.keys())
        return EpochParams(
            **{
                field: [
                    jnp.asarray(a=f[k])
                    for k in sorted(
                        (k for k in keys if k.split(sep=":")[0] == field),
                        key=lambda k: int(k.split(sep=":")[1]),
                    )
                ]
                for field in EpochParams._fields
            }
        )


def initial_state(
    g: DeconvolveModel,
    d: DeconvolveModel,
    opt_g: StatelessOptimizer,
    opt_d: StatelessOptimizer,
) -> TrainState:
    return TrainState(
        g_trainable=[v.value for v in g.trainable_variables],
        g_non_trainable=[v.value for v in g.non_trainable_variables],
        d_trainable=[v.value for v in d.trainable_variables],
        d_non_trainable=[v.value for v in d.non_trainable_variables],
        opt_g=[v.value for v in opt_g.variables],
        opt_d=[v.value for v in opt_d.variables],
    )


def _assign(variables: list[KerasVariable], values: Variables) -> None:
    """Write JAX arrays back into a model's `keras.Variable`s."""
    for var, val in zip(variables, values, strict=True):
        var.assign(value=val)


def restore(
    g: DeconvolveModel, d: DeconvolveModel, params: EpochParams, epoch: int, /
) -> None:
    """Write one epoch's parameters back into the live Keras models."""
    chosen: EpochParams = cast(
        typ="EpochParams", val=jax.tree.map(f=operator.itemgetter(epoch), tree=params)
    )
    _assign(g.trainable_variables, values=chosen.g_trainable)
    _assign(g.non_trainable_variables, values=chosen.g_non_trainable)
    _assign(d.trainable_variables, values=chosen.d_trainable)
    _assign(d.non_trainable_variables, values=chosen.d_non_trainable)
