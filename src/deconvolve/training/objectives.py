# Pyrefly checks the array shapes here; ty cannot parse them.
# ty: ignore[invalid-type-form]
"""The losses and penalties of the min-max game, as plain `jnp`.

No model is called here: every function takes the networks' outputs. Each
objective's loss is a sum over a batch and a function of that sum, so a scan can
accumulate over batches and still report a true mean.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol

import jax.numpy as jnp
from beartype import beartype
from jaxtyping import Array, Float, jaxtyped

from ..coretypes import Objective
from ..coretypes.shapes import static_jaxtyping
from .models import epsilon

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Final

    from shape_extensions import IntVar


EPS: Final[float] = epsilon()


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n")
def normalize_weights(
    raw_w: Float[Array, " n"],
    y: Float[Array, " n"],
    mask: Float[Array, " n"],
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
    w_mc_norm: Float[Array, " n"] = (
        raw_w * n_mc / (jnp.sum(a=mask * raw_w * (one - y)) + EPS)
    )
    return jnp.multiply(mask, y + (one - y) * w_mc_norm)


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n")
def weight_dispersion(
    w: Float[Array, " n"],
    y: Float[Array, " n"],
    mask: Float[Array, " n"],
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
    mc: Float[Array, " n"] = mask * (one - y)
    n_mc: Float[Array, ""] = jnp.sum(a=mc)
    mean_w: Float[Array, ""] = jnp.sum(a=mc * w) / (n_mc + EPS)
    return jnp.sum(a=mc * jnp.square(w - mean_w)) / (n_mc + EPS)


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n")
def bce_sums(
    d_out: Float[Array, " n"],
    y: Float[Array, " n"],
    w: Float[Array, " n"],
    mask: Float[Array, " n"],
    /,
) -> Float[Array, " 4"]:
    """The BCE's four sums: nature loss, nature weight, MC loss, MC weight.

    Per class, so that `bce_from_sums` can average each class on its own. Kept
    as sums so a scan can accumulate them across batches and divide once, giving
    a true mean rather than a mean of batch means.
    """
    one: Float[Array, " n"] = jnp.ones_like(a=d_out)
    nature: Float[Array, " n"] = mask * w * y
    mc: Float[Array, " n"] = mask * w * (one - y)
    return jnp.stack(
        arrays=[
            -jnp.sum(a=nature * jnp.log(d_out + EPS)),
            jnp.sum(a=nature),
            -jnp.sum(a=mc * jnp.log(one - d_out + EPS)),
            jnp.sum(a=mc),
        ]
    )


@jaxtyped(typechecker=beartype)
@static_jaxtyping("")
def bce_from_sums(sums: Float[Array, " 4"], /) -> Float[Array, ""]:
    """The weighted BCE: half nature's mean loss, half MC's.

    Each class contributes half however many events it has, so the ratio of MC
    to nature does not change the objective. Averaged over the pooled events
    instead, the divergence `g` reduces would scale as `pi * (1 - pi)` with the
    nature fraction `pi`, while the dispersion penalty would not, and a fixed
    `lambda_dispersion` would pull the weights towards 1 harder the more MC there
    was. An uninformative `d = 1/2` scores `ln 2` at any ratio.

    `EPS` leaves a class that is absent from the batch contributing zero.
    """
    return 0.5 * sums[0] / (sums[1] + EPS) + 0.5 * sums[2] / (sums[3] + EPS)


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n")
def weighted_bce(
    d_out: Float[Array, " n"],
    y: Float[Array, " n"],
    w: Float[Array, " n"],
    mask: Float[Array, " n"],
    /,
) -> Float[Array, ""]:
    """Class-balanced weighted BCE over one batch: `bce_sums`, combined.

    Returns:
        The scalar loss; the shape annotation catches a dropped reduction.
    """
    return bce_from_sums(bce_sums(d_out, y, w, mask))


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n")
def critic_sums(
    f_out: Float[Array, " n"],
    y: Float[Array, " n"],
    w: Float[Array, " n"],
    mask: Float[Array, " n"],
    /,
) -> Float[Array, " 4"]:
    """The critic gap's four sums: data `f`, data count, MC `w*f`, MC weight.

    Per class rather than over the batch, because the gap is a difference of
    two means and a batch's class mix is whatever the permutation drew. Kept
    as sums so a scan can accumulate them across batches and combine once in
    `critic_gap_from_sums`.
    """
    one: Float[Array, " n"] = jnp.ones_like(a=f_out)
    data: Float[Array, " n"] = mask * y
    mc: Float[Array, " n"] = mask * (one - y)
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
    """`E_data[f] - E_sim,w[f]`: the Wasserstein-1 estimate, at an optimal critic.

    The critic ascends it and `g` descends it. Because `normalize_weights` fixes
    the MC weights' sum, a constant offset in `f` cancels out of `g`'s gradient
    exactly as it cancels out of the dual itself.
    """
    return sums[0] / (sums[1] + EPS) - sums[2] / (sums[3] + EPS)


@jaxtyped(typechecker=beartype)
@static_jaxtyping("n d")
def gradient_penalty(
    grad_x: Float[Array, " n d"],
    mask: Float[Array, " n"],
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
@static_jaxtyping("")
def _critic_loss_from_sums(sums: Float[Array, " 4"], /) -> Float[Array, ""]:
    """The critic's unpenalised loss: it ascends the gap, so the negation."""
    return -critic_gap_from_sums(sums)


class _BatchSums(Protocol):
    """One batch reduced to an objective's sums; the four arrays share a length."""

    def __call__[N: IntVar](
        self, d_out: Array[[N]], y: Array[[N]], w: Array[[N]], mask: Array[[N]], /
    ) -> Array: ...


class ObjectiveFns(NamedTuple):
    """`d`'s unpenalised loss under one objective, split in two.

    `sums` reduces a batch to `n_sums` numbers that add across batches, and
    `from_sums` turns them into the loss. Training combines them batch by batch,
    validation once per split, so both report the same quantity.
    """

    sums: _BatchSums
    from_sums: Callable[[Array], Array]
    n_sums: int

    @static_jaxtyping("n")
    def loss(
        self,
        d_out: Float[Array, " n"],
        y: Float[Array, " n"],
        w: Float[Array, " n"],
        mask: Float[Array, " n"],
        /,
    ) -> Float[Array, ""]:
        """The loss over one batch."""
        return self.from_sums(self.sums(d_out, y, w, mask))


OBJECTIVE_FNS: Final[dict[Objective, ObjectiveFns]] = {
    Objective.bce: ObjectiveFns(bce_sums, bce_from_sums, n_sums=4),
    Objective.wasserstein: ObjectiveFns(critic_sums, _critic_loss_from_sums, n_sums=4),
}
