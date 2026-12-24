"""Adversarial training loop for Deconvolve, as a single fused XLA program.

Keras 3 with the JAX backend. The min-max game needs two optimizers driven at
different cadences against a shared loss, which does not fit `Model.fit`, so
this module implements a hand-rolled loop. It follows the standard Keras 3 +
JAX pattern: model state lives in JAX pytrees (`TrainState`) for the duration
of training, updates go through `stateless_call`/`stateless_apply`, and each
step is a single jitted function. Values are written back into the Keras
models at the end so the returned objects are ordinary, saveable
`keras.Model`s.

The training loop is not a Python loop over batches: the dataset is moved to
device once (`deconvolve.data.device`), one epoch is a `lax.scan` over grouped
batch indices, and the epoch loop is a `lax.scan` with a fixed trip count, so a
whole run compiles to one program and the batch gathers fuse into the first
`Dense`. Every epoch's parameters are retained so a checkpoint can be selected
on the host once the scan is done, by detector-level MMD against a validation
subsample.

The loss math is plain `jnp`. `stateless_call`/`stateless_apply` are the only
Keras calls inside the trace. `lax.scan` and `jax.random` are both native JAX.

`train(fused=False)` runs the very same epoch function from an ordinary Python
`while`. It is still one XLA program per epoch, but it keeps breakpoints,
readable tracebacks and host-side logging, which can be helpful for debugging
when a run goes wrong.
"""

from __future__ import annotations

import logging
import operator
import os
from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
import keras
import numpy as np
from beartype import beartype
from jax import lax
from jaxtyping import Array, Float, Int, jaxtyped

# `COMPILE_CACHE_DIR` is a runtime value; `Variables` only annotates, but it
# annotates `@jaxtyped(beartype)` and beartype resolves at decoration time
from ..coretypes import (
    COMPILE_CACHE_DIR,
    DEFAULT_LAMBDA_DISPERSION,
    EVENT_DTYPE,
    LAMBDA_GP,
    Objective,
    Variables,
    artifacts_dir,
)
from ..coretypes.shapes import static_jaxtyping
from ..data import DeviceSplits, EvalSplit, gather, train_indices
from ..instrumentation import is_enabled, phase
from .mmd import bandwidths, build_cache, mmd_curve, subsample_indices, weighted_mmd
from .models import (
    backend,
    build_discriminator,
    build_generator,
    epsilon,
    set_random_seed,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from logging import Logger
    from pathlib import Path
    from typing import Final

    from jax.stages import Compiled
    from jaxtyping import PRNGKeyArray
    from numpy.typing import NDArray

    from ..coretypes import (
        ZXY,
        DatasetSplits,
        DeconvolveModel,
        DiscGradFn,
        EvalStep,
        EventArray,
        GenGradFn,
        KerasVariable,
        StatelessOptimizer,
        TrainStep,
    )
    from ..data import TrainSplit


logger: Logger = logging.getLogger(name=__name__)

if backend() != "jax":
    # Importing `keras` before `deconvolve` wins the race for the backend, and the
    # jitted steps below fail deep inside a trace.
    raise RuntimeError(
        "deconvolve.training.engine requires the JAX backend, got "
        f"{backend()!r}. "
        "Import `deconvolve` (or any deconvolve.* module) before `keras`, or set "
        "KERAS_BACKEND=jax in the environment."
    )

EPS: Final[float] = epsilon()
_HISTORY_KEYS: Final[tuple[str, str, str]] = ("train_d", "train_g", "val_d")
"""The per-epoch history columns the scan records.

Every column is `d`'s unpenalised loss on the same scale -- the weighted BCE,
or under `Objective.wasserstein` the negated critic gap (`_make_pass` negates
`g_loss` back before recording it, so `train_g` is that loss at the
generator's batch rather than the objective g descends). Validation measures
it in exactly one place: `eval_step` runs once per epoch and both networks are
scored by that number.
"""

# Fixed subsample size for the detector-level MMD comparison selection reads.
# The unbiased estimator has a resolution floor around 5e-4 in MMD^2, measured
# at m=8192 (not this m); the floor scales approximately as 1/m, so 16384 is
# chosen to sit below that figure. Measuring the floor at this operating point
# -- rather than extrapolating to it -- is still outstanding work.
MMD_SUBSAMPLE: Final[int] = 16384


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


class RunCarry(NamedTuple):
    """What crosses an epoch boundary in the `lax.scan` over epochs.

    Everything else -- the per-epoch `(train_d, train_g, val_d)` row and the
    full `EpochParams` -- is a `scan` output, not carried state.

    Attributes:
        key: The random key, split once per epoch.
    """

    state: TrainState
    key: PRNGKeyArray


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n")
def normalize_weights(
    raw_w: Float[Array | NDArray[EVENT_DTYPE], " n"],
    y: Float[Array | NDArray[EVENT_DTYPE], " n"],
    mask: Float[Array | NDArray[EVENT_DTYPE], " n"],
    /,
) -> Float[Array, " n"]:
    """Per-batch weights: fixed at 1 for nature, renormalized to count for MC.

    `raw_w` is the raw generator output for every event in the batch, already
    squeezed to one dimension. Data events (y=1) are pinned to weight 1; MC
    events (y=0) are rescaled so their weights sum to the MC event count,
    preserving the per-class normalization.

    The y=1 entries of `raw_w` are multiplied by (1 - y) = 0 in both the sum
    and the result, so `g`'s output on data rows, which are `z_true`, never
    reaches the loss or its gradient.

    `mask` is 1 for a real event and 0 for a padding row, and it enters every
    sum so a padded eval batch gives exactly the value the unpadded one would.
    On the training path the mask is all ones and this is the plain form.
    """
    one: Float[Array, " n"] = jnp.ones_like(a=y)
    n_mc: Float[Array, ""] = jnp.sum(a=mask * (one - y))
    # `np.double`, alone among the annotations here: the numpy stubs promote
    # `ndarray * <unknown>` to float64, so an `EVENT_DTYPE` union member does not
    # typecheck. At runtime `n_mc` is a JAX array and takes the operation, so
    # this is always `Array` -- the double is a stub artefact, not a dtype.
    w_mc_norm: Float[Array | NDArray[np.double], " n"] = (
        raw_w * n_mc / (jnp.sum(a=mask * raw_w * (one - y)) + EPS)
    )
    return jnp.multiply(mask, y + (one - y) * w_mc_norm)


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n")
def weight_dispersion(
    w: Float[Array | NDArray[EVENT_DTYPE], " n"],
    y: Float[Array | NDArray[EVENT_DTYPE], " n"],
    mask: Float[Array | NDArray[EVENT_DTYPE], " n"],
    /,
) -> Float[Array, ""]:
    """How far the generator has travelled from `w = 1`, as one number.

    The variance of the normalised MC weights. It is the natural regulariser
    here because it has a **target** rather than being a free dial:
    `benchmarks/README.md` §2 measures the oracle's ESS at 80.1% against Deconvolve's
    73.3%, so Deconvolve's weights are more dispersed than the truth's. For weights of
    mean 1 the identity is `ESS/n = 1 / (1 + Var(w))`, putting the oracle at
    0.249 and Deconvolve at 0.364 — a coefficient can be tuned to close that gap.

    Nature's rows are excluded, not merely down-weighted: `normalize_weights`
    pins them to exactly 1 and no gradient reaches `g` through them, so
    including them would scale the penalty by the class balance and measure
    nothing. Padded rows go out through `mask`, so a padded batch reports what
    an unpadded one would.

    Variance rather than `E[w log w]` (the KL from nominal, the other canonical
    choice): the two agree to leading order in the dispersion, this one maps
    onto the stated ESS target in closed form, and it has no logarithm to
    protect at small `w`.
    """
    one: Float[Array, " n"] = jnp.ones_like(a=y)
    mc: Float[Array | NDArray[EVENT_DTYPE], " n"] = mask * (one - y)
    n_mc: Float[Array, ""] = jnp.sum(a=mc)
    mean_w: Float[Array, ""] = jnp.sum(a=mc * w) / (n_mc + EPS)
    return jnp.sum(a=mc * jnp.square(w - mean_w)) / (n_mc + EPS)


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n")
def bce_sums(
    d_out: Float[Array | NDArray[EVENT_DTYPE], " n"],
    y: Float[Array | NDArray[EVENT_DTYPE], " n"],
    w: Float[Array | NDArray[EVENT_DTYPE], " n"],
    mask: Float[Array | NDArray[EVENT_DTYPE], " n"],
    /,
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """Masked weighted BCE, unnormalized, paired with the count it divides by.

    So a scan can accumulate across batches and divide once with
    `jnp.sum(...) / n` rather than a mean.
    """
    one: Float[Array, " n"] = jnp.ones_like(a=d_out)
    terms: Float[Array | NDArray[EVENT_DTYPE], " n"] = w * y * jnp.log(
        d_out + EPS
    ) + w * (one - y) * jnp.log(one - d_out + EPS)
    return -jnp.sum(a=mask * terms), jnp.sum(a=mask)


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n")
def weighted_bce(
    d_out: Float[Array | NDArray[EVENT_DTYPE], " n"],
    y: Float[Array | NDArray[EVENT_DTYPE], " n"],
    w: Float[Array | NDArray[EVENT_DTYPE], " n"],
    mask: Float[Array | NDArray[EVENT_DTYPE], " n"],
    /,
) -> Float[Array, ""]:
    """Weighted binary cross-entropy over one batch: `bce_sums`, divided out.

    Returns:
        The scalar loss; the shape annotation catches a dropped reduction.
    """
    total, count = bce_sums(d_out, y, w, mask)
    return total / count


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n")
def critic_sums(
    f_out: Float[Array | NDArray[EVENT_DTYPE], " n"],
    y: Float[Array | NDArray[EVENT_DTYPE], " n"],
    w: Float[Array | NDArray[EVENT_DTYPE], " n"],
    mask: Float[Array | NDArray[EVENT_DTYPE], " n"],
    /,
) -> Float[Array, " 4"]:
    """The critic gap's four sums: data `f`, data count, MC `w*f`, MC weight.

    Per class rather than over the batch, because the gap is a difference of
    two means and a batch's class mix is whatever the permutation drew. Kept
    as sums so a scan can accumulate them across batches and combine once in
    `critic_gap_from_sums`.
    """
    one: Float[Array, " n"] = jnp.ones_like(a=f_out)
    data: Float[Array | NDArray[EVENT_DTYPE], " n"] = mask * y
    mc: Float[Array | NDArray[EVENT_DTYPE], " n"] = mask * (one - y)
    return jnp.stack(
        arrays=[
            jnp.sum(a=data * f_out),
            jnp.sum(a=data),
            jnp.sum(a=mc * w * f_out),
            jnp.sum(a=mc * w),
        ]
    )


@jaxtyped(typechecker=beartype)
@static_jaxtyping("")
def critic_gap_from_sums(sums: Float[Array, " 4"], /) -> Float[Array, ""]:
    """`E_data[f] - E_sim,w[f]`: the Wasserstein-1 estimate, at an optimal critic."""
    return sums[0] / (sums[1] + EPS) - sums[2] / (sums[3] + EPS)


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n")
def critic_gap(
    f_out: Float[Array | NDArray[EVENT_DTYPE], " n"],
    y: Float[Array | NDArray[EVENT_DTYPE], " n"],
    w: Float[Array | NDArray[EVENT_DTYPE], " n"],
    mask: Float[Array | NDArray[EVENT_DTYPE], " n"],
    /,
) -> Float[Array, ""]:
    """The critic gap over one batch: `critic_sums`, combined.

    The critic ascends it and `g` descends it. Because `normalize_weights` fixes
    the MC weights' sum, a constant offset in `f` cancels out of `g`'s gradient
    exactly as it cancels out of the dual itself.
    """
    return critic_gap_from_sums(critic_sums(f_out, y, w, mask))


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n d")
def gradient_penalty(
    grad_x: Float[Array, " n d"],
    mask: Float[Array | NDArray[EVENT_DTYPE], " n"],
    /,
) -> Float[Array, ""]:
    """One-sided penalty `max(0, |grad_x f| - 1)^2`, averaged over the rows.

    One-sided, not WGAN-GP's two-sided `(|grad_x f| - 1)^2`: the Lipschitz
    bound is an inequality, and here enforcing it as an equality is fatal.
    The detector-level gap is tiny, so pinning the slope to 1 everywhere on
    the support swamps the signal and locks the critic's shape -- on the 1D
    Gaussian, lambda_gp >= 1 left the critic unable to reach a positive gap
    at all and selection fell back to epoch 1, where one-sided matched BCE.

    Evaluated at the batch's own points rather than at WGAN-GP's interpolates:
    a batch's class mix is random, so there is no fixed-shape pairing of data
    with MC to interpolate between, and the penalty then needs no random key
    threaded through the scan. Unweighted, because it constrains `f` on the
    support rather than estimating anything over the reweighted measure. The
    `EPS` keeps the norm differentiable at a zero gradient.
    """
    norm: Float[Array, " n"] = jnp.sqrt(jnp.sum(a=jnp.square(grad_x), axis=-1) + EPS)
    excess: Float[Array, " n"] = jnp.maximum(norm - 1.0, 0.0)
    return jnp.sum(a=mask * jnp.square(excess)) / jnp.sum(a=mask)


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n")
def critic_loss(
    f_out: Float[Array | NDArray[EVENT_DTYPE], " n"],
    y: Float[Array | NDArray[EVENT_DTYPE], " n"],
    w: Float[Array | NDArray[EVENT_DTYPE], " n"],
    mask: Float[Array | NDArray[EVENT_DTYPE], " n"],
    /,
) -> Float[Array, ""]:
    """The critic's unpenalised loss: it ascends the gap, so the negation."""
    return -critic_gap(f_out, y, w, mask)


@static_jaxtyping("n")
def _bce_sum_vector(
    d_out: Float[Array, " n"],
    y: Float[Array, " n"],
    w: Float[Array, " n"],
    mask: Float[Array, " n"],
    /,
) -> Float[Array, " 2"]:
    return jnp.stack(arrays=bce_sums(d_out, y, w, mask))


_OBJECTIVE_FNS: Final[
    dict[Objective, tuple[Callable[..., Array], Callable[..., Array]]]
] = {
    Objective.bce: (weighted_bce, _bce_sum_vector),
    Objective.wasserstein: (critic_loss, critic_sums),
}
"""Each objective's `(loss over a batch, eval sums over a batch)`: `d`'s
unpenalised loss, and the sums `_make_eval` accumulates to rebuild it."""


@static_jaxtyping("n d")
def _input_gradients(
    d: DeconvolveModel,
    d_trainable: Variables,
    d_non_trainable: Variables,
    x: Float[Array, " n d"],
    /,
) -> Float[Array, " n d"]:
    """Every row's `grad_x f(x)`, from one backward pass.

    `d` is Dense-only, so no op couples rows and the gradient of the batch's
    summed score is each row's own input gradient -- no `vmap` needed. A layer
    that mixes rows (BatchNorm) would make this silently wrong.
    """

    def _summed(inputs: Float[Array, " n d"]) -> Float[Array, ""]:
        out, _ = d.stateless_call(
            trainable_variables=d_trainable,
            non_trainable_variables=d_non_trainable,
            inputs=inputs,
            training=True,
        )
        return jnp.sum(a=out)

    return cast(typ="Array", val=jax.grad(_summed)(x))


def _make_steps(
    g: DeconvolveModel,
    d: DeconvolveModel,
    opt_g: StatelessOptimizer,
    opt_d: StatelessOptimizer,
    # No default: `train` always passes it, and a second copy of the shipped
    # value here is a second place for it to drift.
    lambda_dispersion: float,
    *,
    objective: Objective = Objective.bce,
    lambda_gp: float = 0.0,
) -> tuple[TrainStep, TrainStep, EvalStep]:
    """Build the jitted disc/gen/eval steps, closing over the models.

    The models are captured rather than passed so jit sees only array
    arguments; each returned function is traced once per input shape.

    `objective` is resolved here, in Python, so each choice traces to its own
    program and the BCE path is unchanged by the Wasserstein one existing.
    Whatever the objective, the number each step reports is `d`'s unpenalised
    loss -- the BCE, or the negated critic gap -- so the history keeps one
    sign convention and one scale. `lambda_gp` only enters the Wasserstein
    critic's loss.
    """
    wasserstein: bool = objective == Objective.wasserstein

    @jaxtyped(typechecker=beartype)
    @static_jaxtyping("n d")
    def _weights(
        g_trainable: Variables,
        g_non_trainable: Variables,
        z: Float[Array, " n d"],
        y: Float[Array, " n"],
        mask: Float[Array, " n"],
        training: bool,
    ) -> tuple[Float[Array, " n"], Variables]:
        raw_w, g_non_trainable = g.stateless_call(
            trainable_variables=g_trainable,
            non_trainable_variables=g_non_trainable,
            inputs=z,
            training=training,
        )
        return normalize_weights(
            jnp.squeeze(a=raw_w, axis=-1), y, mask
        ), g_non_trainable

    d_loss, d_sums = _OBJECTIVE_FNS[objective]

    @jaxtyped(typechecker=beartype)
    @static_jaxtyping("n d")
    def _disc_loss(
        d_trainable: Variables,
        d_non_trainable: Variables,
        x: Float[Array, " n d"],
        y: Float[Array, " n"],
        w: Float[Array, " n"],
        mask: Float[Array, " n"],
    ) -> tuple[Float[Array, ""], tuple[Variables, Float[Array, ""]]]:
        d_out, d_non_trainable = d.stateless_call(
            trainable_variables=d_trainable,
            non_trainable_variables=d_non_trainable,
            inputs=x,
            training=True,
        )
        loss: Float[Array, ""] = d_loss(jnp.squeeze(a=d_out, axis=-1), y, w, mask)
        if not wasserstein:
            return loss, (d_non_trainable, loss)
        # Penalised for the gradient, reported without, as `_gen_loss` does.
        penalised: Float[Array, ""] = loss + lambda_gp * gradient_penalty(
            _input_gradients(d, d_trainable, d_non_trainable, x), mask
        )
        return penalised, (d_non_trainable, loss)

    @jaxtyped(typechecker=beartype)
    @static_jaxtyping("n d")
    def _gen_loss(
        g_trainable: Variables,
        g_non_trainable: Variables,
        d_trainable: Variables,
        d_non_trainable: Variables,
        z: Float[Array, " n d"],
        x: Float[Array, " n d"],
        y: Float[Array, " n"],
        mask: Float[Array, " n"],
    ) -> tuple[Float[Array, ""], tuple[Variables, Float[Array, ""]]]:
        w, g_non_trainable = _weights(
            g_trainable, g_non_trainable, z, y, mask, training=True
        )
        d_out, _ = d.stateless_call(
            trainable_variables=d_trainable,
            non_trainable_variables=d_non_trainable,
            inputs=x,
            training=False,
        )
        # g maximizes the loss that d minimizes, so its loss is the negation:
        # minus the BCE, or the critic gap itself.
        adversarial: Float[Array, ""] = -d_loss(
            jnp.squeeze(a=d_out, axis=-1), y, w, mask
        )
        # The penalty steers the gradient but is kept out of the reported
        # number: CLAUDE.md's Training Loop documents the history's three
        # columns as one weighted BCE on one scale, and `losses.pdf` would
        # otherwise plot a penalised curve against two unpenalised ones.
        penalised: Float[Array, ""] = adversarial + lambda_dispersion * (
            weight_dispersion(w, y, mask)
        )
        return penalised, (g_non_trainable, adversarial)

    disc_grad_fn: DiscGradFn = jax.value_and_grad(fun=_disc_loss, has_aux=True)
    gen_grad_fn: GenGradFn = jax.value_and_grad(fun=_gen_loss, has_aux=True)

    @jaxtyped(typechecker=beartype)
    @static_jaxtyping("n d")
    def disc_step(
        state: TrainState,
        z: Float[Array, " n d"],
        x: Float[Array, " n d"],
        y: Float[Array, " n"],
        mask: Float[Array, " n"],
    ) -> tuple[TrainState, Float[Array, ""]]:
        """One discriminator update; g is frozen."""
        # Computed outside differentiated function, so the weights are constants
        w, _ = _weights(
            state.g_trainable, state.g_non_trainable, z, y, mask, training=False
        )
        (_penalised, (d_non_trainable, loss)), grads = disc_grad_fn(
            state.d_trainable, state.d_non_trainable, x, y, w, mask
        )
        d_trainable, opt_d_vars = opt_d.stateless_apply(
            optimizer_variables=state.opt_d,
            grads=grads,
            trainable_variables=state.d_trainable,
        )
        return (
            state._replace(
                d_trainable=d_trainable,
                d_non_trainable=d_non_trainable,
                opt_d=opt_d_vars,
            ),
            loss,
        )

    @jaxtyped(typechecker=beartype)
    @static_jaxtyping("n d")
    def gen_step(
        state: TrainState,
        z: Float[Array, " n d"],
        x: Float[Array, " n d"],
        y: Float[Array, " n"],
        mask: Float[Array, " n"],
    ) -> tuple[TrainState, Float[Array, ""]]:
        """One generator update; d is frozen (it enters only as a constant)."""
        (_penalised, (g_non_trainable, adversarial)), grads = gen_grad_fn(
            state.g_trainable,
            state.g_non_trainable,
            state.d_trainable,
            state.d_non_trainable,
            z,
            x,
            y,
            mask,
        )
        g_trainable, opt_g_vars = opt_g.stateless_apply(
            optimizer_variables=state.opt_g,
            grads=grads,
            trainable_variables=state.g_trainable,
        )
        return (
            state._replace(
                g_trainable=g_trainable,
                g_non_trainable=g_non_trainable,
                opt_g=opt_g_vars,
            ),
            # The unpenalised adversarial loss, so what `scan` records stays on
            # the same scale as `train_d` and `val_d`.
            adversarial,
        )

    @jaxtyped(typechecker=beartype)
    @static_jaxtyping("n d k")
    def eval_step(
        state: TrainState,
        z: Float[Array, " n d"],
        x: Float[Array, " n d"],
        y: Float[Array, " n"],
        mask: Float[Array, " n"],
    ) -> Float[Array, " k"]:
        """`d`'s loss as sums, no updates, both models in inference mode."""
        w, _ = _weights(
            state.g_trainable, state.g_non_trainable, z, y, mask, training=False
        )
        d_out, _ = d.stateless_call(
            trainable_variables=state.d_trainable,
            non_trainable_variables=state.d_non_trainable,
            inputs=x,
            training=False,
        )
        return d_sums(jnp.squeeze(a=d_out, axis=-1), y, w, mask)

    return disc_step, gen_step, eval_step


def _make_pass(
    train: TrainSplit,
    disc_step: TrainStep,
    gen_step: TrainStep,
    *,
    batch_size: int,
    n_disc_steps: int,
) -> Callable[
    [TrainState, PRNGKeyArray], tuple[TrainState, Float[Array, ""], Float[Array, ""]]
]:
    """Build the scanned pass over one epoch's grouped batch indices.

    `d` updates every batch and `g` once per group of `n_disc_steps`, the usual
    adversarial cadence, giving the discriminator a head start each round. The
    generator loss is negated back to d's sign convention so the two curves
    stay directly comparable in the history.
    """

    @static_jaxtyping("b")
    def _disc_body(
        state: TrainState, idx: Int[Array, " b"]
    ) -> tuple[TrainState, Float[Array, ""]]:
        z, x, y = gather(train, idx)
        return disc_step(state, z, x, y, jnp.ones_like(a=y))

    @static_jaxtyping("s b")
    def _group(
        state: TrainState, group_idx: Int[Array, "s b"]
    ) -> tuple[TrainState, tuple[Float[Array, " s"], Float[Array, ""]]]:
        state, d_losses = lax.scan(f=_disc_body, init=state, xs=group_idx)
        # The generator updates once per group, on the group's first batch.
        z, x, y = gather(train, group_idx[0])
        state, g_loss = gen_step(state, z, x, y, jnp.ones_like(a=y))
        return state, (d_losses, -g_loss)

    @static_jaxtyping("groups disc batch")
    def one_pass(
        state: TrainState, key: PRNGKeyArray
    ) -> tuple[TrainState, Float[Array, ""], Float[Array, ""]]:
        idx: Int[Array, "groups disc batch"] = train_indices(
            key, train.n, batch_size, n_disc_steps
        )
        state, (d_losses, g_losses) = lax.scan(f=_group, init=state, xs=idx)
        return (
            state,
            jnp.sum(a=d_losses) / d_losses.size,
            jnp.sum(a=g_losses) / g_losses.size,
        )

    return one_pass


def _make_eval(
    eval_step: EvalStep,
    *,
    objective: Objective = Objective.bce,
) -> Callable[[TrainState, EvalSplit], Float[Array, ""]]:
    """Build the scanned forward pass over a pre-batched, masked split.

    The scan adds up whatever sums `eval_step` hands back; `objective` says
    how they combine into the one validation number once the split is done.
    """

    # Four sums or two, depending on `objective`, so the length goes unnamed.
    @static_jaxtyping("")
    def _combine(sums: Float[Array, " _"]) -> Float[Array, ""]:
        if objective == Objective.wasserstein:
            return -critic_gap_from_sums(sums)
        return sums[0] / sums[1]

    @static_jaxtyping("k")
    def evaluate(state: TrainState, split: EvalSplit) -> Float[Array, ""]:
        @static_jaxtyping("b d")
        def _body(
            acc: Float[Array, " k"],
            batch: tuple[Float[Array, "b d"], ...],
        ) -> tuple[Float[Array, " k"], None]:
            z, x, y, mask = batch
            return acc + eval_step(state, z, x, y, mask), None

        # `critic_sums` has four, `bce_sums` two.
        k: int = 4 if objective == Objective.wasserstein else 2
        zero: Float[Array, " k"] = jnp.zeros(shape=(k,), dtype=split.z.dtype)
        sums, _ = lax.scan(
            f=_body, init=zero, xs=(split.z, split.x, split.y, split.mask)
        )
        return _combine(sums)

    return evaluate


@static_jaxtyping("")
def _make_epoch(
    data: DeviceSplits,
    one_pass: Callable[
        [TrainState, PRNGKeyArray],
        tuple[TrainState, Float[Array, ""], Float[Array, ""]],
    ],
    evaluate: Callable[[TrainState, EvalSplit], Float[Array, ""]],
    *,
    n_epochs: int,
    log_every: int,
) -> Callable[
    [RunCarry, Int[Array, ""]],
    tuple[RunCarry, tuple[Float[Array, " 3"], EpochParams]],
]:
    """Build the pure ``(RunCarry, epoch) -> (RunCarry, outputs)`` scan body.

    Nothing about model quality is decided here. The loop trains, records, and
    emits; selection is a host-side read of what it emitted, keeping `z_true`
    out of the traced program entirely.
    """

    def _log(
        epoch: Int[Array, ""],
        train_d: Float[Array, ""],
        train_g: Float[Array, ""],
        val_d: Float[Array, ""],
    ) -> None:
        logger.info(
            "Epoch %3d/%d  D: %.4f  G: %.4f  | Val: %.4f",
            int(epoch) + 1,
            n_epochs,
            float(train_d),
            float(train_g),
            float(val_d),
        )

    def epoch(
        carry: RunCarry, epoch_idx: Int[Array, ""]
    ) -> tuple[RunCarry, tuple[Float[Array, " 3"], EpochParams]]:
        key, subkey = jax.random.split(carry.key)
        state, train_d, train_g = one_pass(carry.state, subkey)
        val_d: Float[Array, ""] = evaluate(state, data.val)
        lax.cond(
            pred=(epoch_idx % log_every) == 0,
            true_fun=lambda: jax.debug.callback(
                _log, epoch_idx, train_d, train_g, val_d, ordered=True
            ),
            false_fun=lambda: None,
        )
        row: Float[Array, " 3"] = jnp.stack(arrays=[train_d, train_g, val_d])
        params = EpochParams(
            g_trainable=state.g_trainable,
            g_non_trainable=state.g_non_trainable,
            d_trainable=state.d_trainable,
            d_non_trainable=state.d_non_trainable,
        )
        return RunCarry(state=state, key=key), (row, params)

    return epoch


def _assign(variables: list[KerasVariable], values: Variables) -> None:
    """Write JAX arrays back into a model's `keras.Variable`s."""
    for var, val in zip(variables, values, strict=False):
        var.assign(value=val)


def _initial_state(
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


@static_jaxtyping("epochs")
def _run(
    carry: RunCarry,
    epoch: Callable[[RunCarry, Array], tuple[RunCarry, tuple[Array, EpochParams]]],
    *,
    n_epochs: int,
    fused: bool,
) -> tuple[RunCarry, Float[Array, "epochs 3"], EpochParams]:
    """Drive the epoch loop, either inside XLA or from Python."""
    steps: Int[Array, " epochs"] = jnp.arange(start=n_epochs, dtype=jnp.int32)
    if fused:

        def scan_epochs(
            c: RunCarry, xs: Array
        ) -> tuple[RunCarry, tuple[Array, EpochParams]]:
            return lax.scan(epoch, c, xs)

        run = jax.jit(scan_epochs)
        if is_enabled():
            # Ahead-of-time, so the timer can see where compile ends and
            # execution begins. `lower().compile()` then calling the compiled
            # object does the same work `run(carry, steps)` does internally,
            # persistent cache included, split at a boundary an ordinary call
            # does not expose. Gated, so the default path stays the single
            # call `TestFusion` pins.
            with phase("compile") as timer:
                compiled: Compiled = timer.block(run.lower(carry, steps).compile())
            with phase("epochs") as timer:
                carry, (rows, params) = timer.block(
                    cast(
                        typ="tuple[RunCarry, tuple[Array, EpochParams]]",
                        val=compiled(carry, steps),
                    )
                )
            return carry, rows, params
        carry, (rows, params) = run(carry, steps)
        return carry, rows, params
    step = jax.jit(epoch)
    rows_out: list[Array] = []
    params_out: list[EpochParams] = []
    for i in range(n_epochs):
        carry, (row, params) = step(carry, steps[i])
        rows_out.append(row)
        params_out.append(params)

    def stack(*leaves: Array) -> Array:
        return jnp.stack(arrays=leaves)

    stacked: EpochParams = cast(
        typ="EpochParams",
        val=jax.tree.map(stack, *params_out),
    )
    return carry, jnp.stack(arrays=rows_out), stacked


def _restore(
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
def _weights_per_epoch(
    g: DeconvolveModel, params: EpochParams, z: EventArray, /
) -> Float[Array, "epochs m"]:
    """`g`'s raw output on a fixed sample, for every retained epoch.

    A plain Python loop rather than `vmap`: the non-trainable lists are empty
    for these architectures, which gives `vmap` no leaf to infer a batch size
    from, and 100 forward passes of a 34k-parameter MLP is milliseconds.
    """

    @jax.jit
    def one(trainable: Variables, non_trainable: Variables) -> Float[Array, " m"]:
        raw, _ = g.stateless_call(
            trainable_variables=trainable,
            non_trainable_variables=non_trainable,
            inputs=jnp.asarray(a=z),
            training=False,
        )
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


@static_jaxtyping("epochs m")
def _select_by_mmd(
    g: DeconvolveModel,
    d: DeconvolveModel,
    splits: DatasetSplits,
    params: EpochParams,
    history: dict[str, list[float]],
    n_epochs: int,
    seed: int,
) -> tuple[int, float, tuple[float, ...]]:
    """Pick the epoch minimizing detector-level MMD against a val subsample.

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
    raw_w: Float[Array, "epochs m"] = _weights_per_epoch(g, params, z_gen)
    mmd, ess = mmd_curve(cache, raw_w)
    history["val_mmd"] = mmd.tolist()
    history["val_ess"] = ess.tolist()

    best_epoch: int = int(np.argmin(a=mmd))
    logger.info(
        "Restoring epoch %d of %d  (val MMD^2 %.3e, ESS %.0f)",
        best_epoch + 1,
        n_epochs,
        mmd[best_epoch],
        ess[best_epoch],
    )
    _restore(g, d, params, best_epoch)

    # Recomputed on test, because selecting 100 times against one val
    # subsample is exactly the regime where the estimator starts fitting the
    # sample rather than the distribution.
    tx_data, tx_sim, tz_gen = _detector_arrays(
        splits.test.as_arrays(), splits.train.seed + 2, MMD_SUBSAMPLE
    )
    test_cache = build_cache(jnp.asarray(tx_data), jnp.asarray(tx_sim), sigmas=sigmas)
    mmd_test = float(
        weighted_mmd(test_cache, _weights_per_epoch(g, params, tz_gen)[best_epoch])[0]
    )
    logger.info("Test MMD^2: %.3e  (init seed %d)", mmd_test, seed)

    return best_epoch, mmd_test, sigmas


def _use_compilation_cache() -> None:
    """Point XLA's persistent cache at `COMPILE_CACHE_DIR`.

    Compilation is the largest single time cost in a short run:
    `benchmarks/boundary.py` on an A100 measures 4.60s of compile time against
    0.034s per epoch, so a 100-epoch run spends half its wall clock in XLA. The
    cache keys on lowered HLO rather than on Python identity, so a freshly
    built `jax.jit` still hits it. It lives on disk, so an ensemble of N
    interpreters compiling the same architecture pays the cost once instead of
    N times.

    It sets `min_compile_time_secs` to zero rather than leaving JAX's default
    of 1.0s, which would leave Deconvolve's cache entirely empty: the run compiles a
    few dozen executables that total 4.6s and no single one of them clears a
    second.

    Whatever the caller configured wins, so `JAX_COMPILATION_CACHE_DIR`,
    `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS`, or a `jax.config.update`
    before `train` still overrides this, and an unwritable directory costs a
    warning from JAX rather than the run.

    The path is resolved before it is handed over: JAX opens the cache once
    and keeps the string, so the default's leading `.` would follow any later
    `chdir` and turn every write into a `FileNotFoundError` -- which JAX also
    reports as a warning rather than an error, so the run would go on quietly
    recompiling. Resolving pins it to the directory the datasets came from.
    """
    if jax.config.jax_compilation_cache_dir is not None:
        return
    jax.config.update(
        name="jax_compilation_cache_dir", val=str(object=COMPILE_CACHE_DIR.resolve())
    )
    if "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in os.environ:
        jax.config.update(name="jax_persistent_cache_min_compile_time_secs", val=0.0)
    logger.debug("XLA compilation cache: %s", COMPILE_CACHE_DIR.resolve())


@static_jaxtyping("epochs")
def _unpack_history(history: Float[Array, "epochs 3"]) -> dict[str, list[float]]:
    rows: EventArray = np.asarray(a=history)
    return {key: rows[:, i].tolist() for i, key in enumerate(iterable=_HISTORY_KEYS)}


def train(
    splits: DatasetSplits,
    dim: int,
    hidden_units: int,
    n_layers: int,
    seed: int | None,
    n_epochs: int = 100,
    n_disc_steps: int = 5,
    lr_g: float = 3e-5,
    lr_d: float = 1e-4,
    lambda_dispersion: float | None = None,
    log_every: int = 1,
    *,
    objective: Objective = Objective.bce,
    fused: bool = True,
) -> TrainResult:
    """Train the generator and discriminator, then select a checkpoint.

    `seed` seeds weight initialization *only*. The train/val/test split and
    the per-epoch batch order come from the dataset's own seed
    (`DeconvolveDataset`), which draws from an independent generator. Varying
    `seed` across runs therefore estimates training/initialization variance at
    fixed data, i.e., the usual HEP model-uncertainty ensemble, while varying
    the dataset seed instead would fold in split variance.

    The networks are Dense-only with no dropout or batch norm and Adam is
    deterministic, so the two seeds together fully determine a run (up to
    non-deterministic GPU reductions).

    There is no `patience` or `min_delta`: `n_epochs` is a fixed `lax.scan`
    trip count, and every epoch's parameters are retained so selection can
    happen once the scan is done, reading a detector-level MMD curve rather
    than tracking a running best inside the trace.

    Args:
        seed: The weight-initialization seed. `None` draws one from system
            entropy. Either way the value used is returned, so a run stays
            reproducible after the fact without having to decide up front that
            it is worth reproducing.
        n_disc_steps: Discriminator steps per generator step.
        lambda_dispersion: The penalty on the variance of `g`'s weights. `None`
            takes the objective's tuned value (`DEFAULT_LAMBDA_DISPERSION`),
            since the two objectives need values ~30x apart.
        objective: The divergence the game minimizes (see `Objective`). The
            Wasserstein critic gets a linear head and a gradient penalty, and
            both optimizers drop Adam's momentum (beta_1=0, beta_2=0.9), the
            WGAN-GP setting.
        fused: Whether to run the whole epoch loop as one `lax.scan` (the
            default) or drive the identical per-epoch function from a Python
            `while` for debugging; the two must agree bit-for-bit.
    """
    _use_compilation_cache()

    if lambda_dispersion is None:
        lambda_dispersion = DEFAULT_LAMBDA_DISPERSION[objective]

    if seed is None:
        # No-argument SeedSequence always fills `entropy` with int drawn from OS.
        seed = cast(typ=int, val=np.random.SeedSequence().entropy) % 2**31
    set_random_seed(seed)

    batch_size: int = splits.train.batch_size
    with phase("transfer") as timer:
        # The single host->device transfer of a run. Blocked inside the clock,
        # or an async copy is charged to whatever runs next.
        data: DeviceSplits = timer.block(DeviceSplits.from_splits(splits))

    g: DeconvolveModel = build_generator(
        dim=dim, hidden_units=hidden_units, n_layers=n_layers
    )
    wasserstein: bool = objective == Objective.wasserstein
    d: DeconvolveModel = build_discriminator(
        dim=dim, hidden_units=hidden_units, n_layers=n_layers, critic=wasserstein
    )
    # Momentum chases a critic whose target moves every step; WGAN-GP drops it.
    betas: dict[str, float] = {"beta_1": 0.0, "beta_2": 0.9} if wasserstein else {}
    opt_g: StatelessOptimizer = keras.optimizers.Adam(learning_rate=lr_g, **betas)
    opt_d: StatelessOptimizer = keras.optimizers.Adam(learning_rate=lr_d, **betas)
    opt_g.build(g.trainable_variables)
    opt_d.build(d.trainable_variables)

    state: TrainState = _initial_state(g, d, opt_g, opt_d)
    disc_step, gen_step, eval_step = _make_steps(
        g, d, opt_g, opt_d, lambda_dispersion, objective=objective, lambda_gp=LAMBDA_GP
    )
    one_pass: Callable[
        [TrainState, PRNGKeyArray],
        tuple[TrainState, Float[Array, ""], Float[Array, ""]],
    ] = _make_pass(
        data.train,
        disc_step,
        gen_step,
        batch_size=batch_size,
        n_disc_steps=n_disc_steps,
    )
    evaluate: Callable[[TrainState, EvalSplit], Float[Array, ""]] = _make_eval(
        eval_step, objective=objective
    )
    epoch: Callable[
        [RunCarry, Int[Array, ""]],
        tuple[RunCarry, tuple[Float[Array, " 3"], EpochParams]],
    ] = _make_epoch(data, one_pass, evaluate, n_epochs=n_epochs, log_every=log_every)

    # Batch order follows `data_seed`, not the init seed: an ensemble loop over
    # `--seed` must see identical data on every arm.
    carry = RunCarry(state=state, key=jax.random.key(data.data_seed))

    _final, rows, params = _run(carry, epoch, n_epochs=n_epochs, fused=fused)
    history: dict[str, list[float]] = _unpack_history(history=rows)

    with phase("select"):
        best_epoch, mmd_test, sigmas = _select_by_mmd(
            g, d, splits, params, history, n_epochs, seed
        )

    logger.info("Init seed %d", seed)
    return TrainResult(g, d, history, seed, best_epoch, params, mmd_test, sigmas)
