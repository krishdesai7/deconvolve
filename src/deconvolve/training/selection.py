# Pyrefly checks the array shapes here; ty cannot parse them.
# ty: ignore[invalid-type-form, invalid-type-arguments]
"""Checkpoint selection: the epoch with the smallest detector-level MMD.

Host-side, once the scan is done. This is the one module in the training package
that indexes `z` by class, so it is where the rule that nothing here reads
`z_true` is kept: see `_detector_arrays`.
"""

from __future__ import annotations

import logging
import operator
from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from ..coretypes.shapes import static_jaxtyping
from .mmd import bandwidths, build_cache, mmd_curve, subsample_indices, weighted_mmd
from .state import EpochParams, restore

if TYPE_CHECKING:
    from logging import Logger
    from typing import Final

    from jaxtyping import Array, Float
    from numpy.typing import NDArray

    from ..coretypes import (
        ZXY,
        DatasetSplits,
        DeconvolveModel,
        EventArray,
        Variables,
    )
    from .mmd import MMDCache


logger: Logger = logging.getLogger(name=__name__)


# Fixed subsample size for the detector-level MMD comparison selection reads.
# The unbiased estimator has a resolution floor around 5e-4 in MMD^2, measured
# at m=8192 (not this m); the floor scales approximately as 1/m, so 16384 is
# chosen to sit below that figure. Measuring the floor at this operating point
# -- rather than extrapolating to it -- is still outstanding work.
MMD_SUBSAMPLE: Final[int] = 16384


def _detector_arrays(
    zxy: ZXY, seed: int, m: int, /
) -> tuple[EventArray, EventArray, EventArray]:
    """Subsample the detector-level comparison and the generator's input.

    `z` is indexed **only** where `y == 0`. The nature rows of `z` hold
    `z_true`, and this module must never read them -- which is why selection
    is built from `ZXY` rather than from `partition()`, whose `Populations`
    would put truth in scope even if nothing used it.
    """
    nature: NDArray[np.bool] = zxy.y == 1
    mc: NDArray[np.bool] = ~nature
    x_data: EventArray = zxy.x[nature]
    x_sim: EventArray = zxy.x[mc]
    z_gen: EventArray = zxy.z[mc]
    i_d: NDArray[np.intp] = subsample_indices(seed, x_data.shape[0], m)
    i_m: NDArray[np.intp] = subsample_indices(seed + 1, x_sim.shape[0], m)
    return x_data[i_d], x_sim[i_m], z_gen[i_m]


@static_jaxtyping("epochs m")
def weights_per_epoch(
    g: DeconvolveModel, params: EpochParams, z: EventArray, /
) -> Float[Array, "epochs m"]:
    """`g`'s raw output on a fixed sample, for every retained epoch.

    A plain Python loop rather than `vmap`: the non-trainable lists are empty
    for these architectures, which gives `vmap` no leaf to infer a batch size
    from, and 100 forward passes of a 34k-parameter MLP is milliseconds.
    """

    @jax.jit
    def one(trainable: Variables, non_trainable: Variables) -> Float[Array, " m"]:
        raw: Array[[int, 1]] = g.stateless_call(
            trainable_variables=trainable,
            non_trainable_variables=non_trainable,
            inputs=jnp.asarray(a=z),
            training=False,
        )[0]
        return jnp.squeeze(a=raw, axis=-1)

    n_epochs: int = params.g_trainable[0].shape[0]
    return jnp.stack(
        arrays=[
            one(
                [leaf[i] for leaf in params.g_trainable],
                [leaf[i] for leaf in params.g_non_trainable],
            )
            for i in range(n_epochs)
        ]
    )


class Selection(NamedTuple):
    """What host-side selection found, once the scan is done.

    `curves` holds `val_mmd` and `val_ess`, one value per epoch.
    """

    best_epoch: int
    mmd_test: float
    sigmas: tuple[float, ...]
    curves: dict[str, list[float]]


@static_jaxtyping("epochs m")
def select_by_mmd(
    g: DeconvolveModel,
    d: DeconvolveModel,
    splits: DatasetSplits,
    params: EpochParams,
) -> Selection:
    """Restore the epoch minimizing detector-level MMD against a val subsample.

    Host-side, after `_run` -- nothing about model quality is decided in the
    trace. Both subsamples are drawn from `splits.train.seed` (`data_seed`),
    so every hyperparameter arm compares against an identical kernel and
    identical events.
    """
    x_data, x_sim, z_gen = _detector_arrays(
        splits.val.as_arrays(), splits.train.seed, MMD_SUBSAMPLE
    )
    sigmas: tuple[float, ...] = bandwidths(jnp.asarray(a=x_data))
    cache = build_cache(jnp.asarray(a=x_data), jnp.asarray(a=x_sim), sigmas=sigmas)
    raw_w: Float[Array, "epochs m"] = weights_per_epoch(g, params, z_gen)
    mmd, ess = mmd_curve(cache, raw_w)

    best_epoch: int = int(np.argmin(a=mmd))
    logger.info(
        "Restoring epoch %d of %d  (val MMD^2 %.3e, ESS %.0f)",
        best_epoch + 1,
        len(mmd),
        mmd[best_epoch],
        ess[best_epoch],
    )
    restore(g, d, params, best_epoch)

    # Recomputed on test, because selecting 100 times against one val
    # subsample is exactly the regime where the estimator starts fitting the
    # sample rather than the distribution.
    tx_data, tx_sim, tz_gen = _detector_arrays(
        splits.test.as_arrays(), splits.train.seed + 2, MMD_SUBSAMPLE
    )
    test_cache: MMDCache[int] = build_cache(
        jnp.asarray(a=tx_data), jnp.asarray(a=tx_sim), sigmas=sigmas
    )
    best: EpochParams = cast(
        typ="EpochParams",
        val=jax.tree.map(
            f=operator.itemgetter(slice(best_epoch, best_epoch + 1)), tree=params
        ),
    )
    mmd_test = float(weighted_mmd(test_cache, weights_per_epoch(g, best, tz_gen)[0])[0])
    logger.info("Test MMD^2: %.3e", mmd_test)

    return Selection(
        best_epoch=best_epoch,
        mmd_test=mmd_test,
        sigmas=sigmas,
        curves={"val_mmd": mmd.tolist(), "val_ess": ess.tolist()},
    )
