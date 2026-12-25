"""The jitted discriminator, generator and evaluation steps, and their gradients."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
from beartype import beartype
from jaxtyping import Array, Float, jaxtyped

# `Variables` and `TrainState` only annotate, but they annotate
# `@jaxtyped(beartype)` functions and beartype resolves at decoration time
from ..coretypes import Objective, Variables
from ..coretypes.shapes import static_jaxtyping
from .objectives import (
    OBJECTIVE_FNS,
    gradient_penalty,
    normalize_weights,
    weight_dispersion,
)
from .state import TrainState  # ruff: ignore[typing-only-first-party-import]

if TYPE_CHECKING:
    from ..coretypes import (
        DeconvolveModel,
        DiscGradFn,
        EvalStep,
        GenGradFn,
        StatelessOptimizer,
        TrainStep,
    )
    from .objectives import ObjectiveFns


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


def make_steps(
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

    fns: ObjectiveFns = OBJECTIVE_FNS[objective]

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
        loss: Float[Array, ""] = fns.loss(jnp.squeeze(a=d_out, axis=-1), y, w, mask)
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
        adversarial: Float[Array, ""] = -fns.loss(
            jnp.squeeze(a=d_out, axis=-1), y, w, mask
        )
        # The penalty steers the gradient but is kept out of the reported
        # number: `engine._HISTORY_KEYS` documents the history's three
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
        return fns.sums(jnp.squeeze(a=d_out, axis=-1), y, w, mask)

    return disc_step, gen_step, eval_step
