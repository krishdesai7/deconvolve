"""The distance metrics, each scored on device from one `DeviceSamples`.

Per-dimension 1D Wasserstein distances, Jensen-Shannon divergences and
triangular discriminators, plus one joint number per level, the sliced
Wasserstein distance, because every per-dimension metric is blind to
correlations by construction: two samples with identical marginals and different
joint structure score identically on all of them.

**Every one of them runs on device**, on a `DeviceSamples` that uploads the
events once for all of them. The `jnp` implementation is vectorized across
dimensions, so one dispatch computes every column, and only the per-dimension
reduced scalars cross back to the host. Measured at 100k-vs-100k in 6D: ~0.28s
of compute plus a one-time XLA compile.

The reductions over the full sample happen in float32, and each is arranged so
its error is relative to the answer rather than to the largest intermediate. The
Wasserstein distances are those reductions, so they stay `STANDARD_PRECISION`.
The two divergences sum terms that nearly cancel when the histograms agree, so
they are taken from the histograms in `EXTENDED_PRECISION`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from ..coretypes import EXTENDED_PRECISION, STANDARD_PRECISION

if TYPE_CHECKING:
    from typing import Final

    from jax import Array as JaxArray
    from numpy.typing import NDArray

    from ..coretypes import EventArray, JointMetricRecord, MetricRecord


def _as_columns(ref: EventArray, comp: EventArray) -> tuple[EventArray, EventArray]:
    """Both samples as `(n, dim)`, so every kernel below is one shape.

    A flat 1D sample is one feature, not `dim` scalar features, so it becomes a
    single column -- but only when both sides agree on that. A 1D/2D mismatch is
    a caller error rather than something to silently reshape one side of.
    """
    if ref.ndim != comp.ndim:
        raise ValueError(
            f"ref and comp must have the same rank; got {ref.ndim} and {comp.ndim}"
        )
    if ref.ndim == 1:
        return ref.reshape(-1, 1), comp.reshape(-1, 1)
    return ref, comp


class DeviceSamples(NamedTuple):
    """A weighted comparison on device: what every metric below scores.

    Built once per pair of samples with `from_host`, then passed to as many
    metrics as are wanted, so the events are uploaded once however many scores
    are taken of them. `ref` and `comp` are `(n, dim)`; `weights` has one entry
    per event of `comp`, the only side that is ever reweighted.
    """

    ref: JaxArray
    comp: JaxArray
    weights: JaxArray

    @classmethod
    def from_host(
        cls, ref: EventArray, comp: EventArray, weights: EventArray | None = None
    ) -> DeviceSamples:
        """Upload both samples, and the weights if there are any."""
        ref_2d, comp_2d = _as_columns(ref, comp)
        return cls(
            ref=jnp.asarray(a=ref_2d),
            comp=jnp.asarray(a=comp_2d),
            weights=_unit_weights(len(comp_2d))
            if weights is None
            else jnp.asarray(a=weights),
        )

    def unweighted(self) -> DeviceSamples:
        """The same events before reweighting, without uploading them again."""
        return self._replace(weights=_unit_weights(self.comp.shape[0]))


def _unit_weights(n: int, /) -> JaxArray:
    """Unweighted is `weights = 1`, not a separate branch.

    A `None` would be a different trace and so a second XLA compile of every
    kernel below, for a multiplication by one.
    """
    return jnp.ones(shape=(n,), dtype=STANDARD_PRECISION)


def _bin_edges(ref: JaxArray, comp: JaxArray, n_bins: int) -> EventArray:
    """`(dim, n_bins + 1)` uniform edges over each dimension's combined range.

    Built on the host with `np.linspace` rather than on device, because the
    edges are the one thing both histograms have to agree on bit-for-bit and
    recomputing them as `lo + (hi - lo) * t` rounds differently in the last ulp
    -- enough to drop a value sitting on a boundary into the neighbouring bin.
    Only the `2 x dim` extrema cross back to get them, so this costs nothing.

    They come back at **`STANDARD_PRECISION`**, and that is not incidental: at the
    float32 pin JAX truncates a float64 array on its way into a traced function,
    so float64 edges would be re-rounded at that boundary and the bin a value lands in
    would stop matching the edges the host computed.
    """
    lo: EventArray = np.asarray(
        a=jnp.minimum(ref.min(axis=0), comp.min(axis=0)), dtype=STANDARD_PRECISION
    )
    hi: EventArray = np.asarray(
        a=jnp.maximum(ref.max(axis=0), comp.max(axis=0)), dtype=STANDARD_PRECISION
    )
    edges: NDArray[np.floating] = np.linspace(
        start=lo, stop=hi, num=n_bins + 1, axis=-1
    )
    return edges.astype(STANDARD_PRECISION)


def _counts(x: JaxArray, edges: JaxArray, weights: JaxArray) -> JaxArray:
    """Weighted bin counts per column, `(dim, n_bins)`.

    `searchsorted(..., "right") - 1` reproduces `np.histogram`'s placement
    against explicit edges; the clip is its closed last bin, which is where
    the maxima land.

    The weights are **centered before they are scattered**, and the mean
    added back through the exact count. Scattering them raw would sum ~200
    values of magnitude ~1 per bin in float32; centering leaves the scatter
    summing residuals instead, an order of magnitude smaller, while the
    integer count it is added back to is exact in float32 out to 2**24, far
    above any sample this runs on. Measured against float64, this lands the
    JS divergence within 9e-9 -- the difference between reaching the sixth
    decimal `metrics.json` prints and not.

    The mean is itself a float32 reduction and carries its own error, which
    does not matter: it multiplies every bin of the column by the same factor,
    and `_normalize` divides it straight back out.

    **The scatter is not deterministic on a GPU.** Many events share a bin, so
    `.at[].add` accumulates atomically and the summation order varies between
    passes: two calls of this function on identical input return counts
    differing in the last float32 ulp, worth ~4e-8 relative on a JS divergence
    downstream. That is accepted rather than fixed -- the alternatives are a
    sorted segment-sum or a one-hot matmul over the full sample, real cost for
    a reduction that is currently free -- but it means nothing may assume two
    histograms of the same data are bit-identical.
    """
    n_bins: int = edges.shape[1] - 1

    def one_column(col: JaxArray, col_edges: JaxArray, w: JaxArray) -> JaxArray:
        mean_weight: JaxArray = jnp.mean(a=w)
        residuals: JaxArray = w - mean_weight
        index: JaxArray = jnp.clip(
            jnp.searchsorted(a=col_edges, v=col, side="right") - 1,
            min=0,
            max=n_bins - 1,
        )
        empty: JaxArray = jnp.zeros(shape=(n_bins,), dtype=STANDARD_PRECISION)
        count: JaxArray = empty.at[index].add(values=jnp.ones_like(a=residuals))
        residual: JaxArray = empty.at[index].add(values=residuals)
        return count * mean_weight + residual

    # arguments must be positional, not keyword, for vmap
    weight_axis = None if weights.ndim == 1 else 0
    counts: JaxArray = jax.vmap(one_column, in_axes=(1, 0, weight_axis))(
        x, edges, weights
    )
    return counts


def _cdf_gap_integral(ref: JaxArray, comp: JaxArray, weights: JaxArray) -> JaxArray:
    """`integral |F_ref - F_comp| dt` per column: the 1D Wasserstein-1 distance.

    Sort the pooled values, accumulate the two sides' normalized weights into a
    step CDF, integrate the gap -- the estimator
    `scipy.stats.wasserstein_distance` defines, vectorized over columns so one
    dispatch does every dimension. Named as the definition, not as a call: the
    agreement is asserted against scipy in `tests/test_evaluate_metrics.py`,
    which is the only place in this package that still imports it.

    The two CDFs are *never* accumulated separately. Each climbs to 1 while
    their difference stays at the order of the distance being measured, so
    subtracting them afterwards cancels away most of a float32 mantissa.
    Cumulatively summing the signed weights instead keeps the running value at
    the size of the answer, which makes the float32 error relative to it rather
    than to 1 -- and costs one scan instead of two.
    """
    n: int = ref.shape[0]
    # A shared weight column broadcasts across the sort orders. IBU has
    # one column per observable, each with its own normalization.
    w = weights[:, None] if weights.ndim == 1 else weights.T
    signed: JaxArray = jnp.concatenate(
        arrays=[
            jnp.full(
                shape=(n, w.shape[1]), fill_value=1.0 / n, dtype=STANDARD_PRECISION
            ),
            -w / jnp.sum(a=w, axis=0),
        ]
    )
    pooled: JaxArray = jnp.concatenate([ref, comp], axis=0)
    order: JaxArray = jnp.argsort(a=pooled, axis=0)
    values: JaxArray = jnp.take_along_axis(arr=pooled, indices=order, axis=0)
    gap: JaxArray = jnp.cumsum(
        a=jnp.take_along_axis(arr=signed, indices=order, axis=0),
        axis=0,
    )
    return jnp.sum(a=jnp.abs(gap[:-1]) * jnp.diff(a=values, axis=0), axis=0)


@jax.jit
def _histogram_kernel(
    ref: JaxArray, comp: JaxArray, weights: JaxArray, edges: JaxArray
) -> tuple[JaxArray, JaxArray]:
    ones: JaxArray = jnp.ones(shape=(ref.shape[0],), dtype=STANDARD_PRECISION)
    return _counts(ref, edges, weights=ones), _counts(comp, edges, weights)


@jax.jit
def _metrics_kernel(
    ref: JaxArray, comp: JaxArray, weights: JaxArray, edges: JaxArray
) -> tuple[JaxArray, JaxArray, JaxArray]:
    ones: JaxArray = jnp.ones(shape=(ref.shape[0],), dtype=STANDARD_PRECISION)
    return (
        _cdf_gap_integral(ref, comp, weights),
        _counts(ref, edges, weights=ones),
        _counts(comp, edges, weights),
    )


def _normalize(counts: JaxArray) -> NDArray[EXTENDED_PRECISION]:
    """Bin counts to probability masses, on the host in `EXTENDED_PRECISION`.

    The counts come back from device in float32, the dtype the scatter that
    produced them sums in. They are widened here because the divergences
    downstream cancel: close to agreement the terms of the JS sum are first
    order in `p - q` while the sum is second order, so float32 rounding of the
    terms would swamp a small divergence. An all-zero histogram is left
    unnormalized rather than divided by zero.
    """
    dense: NDArray[EXTENDED_PRECISION] = np.asarray(a=counts, dtype=EXTENDED_PRECISION)
    total: NDArray[EXTENDED_PRECISION] = dense.sum(axis=1, keepdims=True)
    return dense / np.where(total > 0, total, 1.0)


def wd_per_dim(
    samples: DeviceSamples,
) -> EventArray:
    """1D Wasserstein distance per dimension.

    `weights` reweights `comp` only, and is normalized, so scaling all of them
    by a constant cannot change a distance.
    """
    ref, comp, weights = samples
    return np.asarray(a=_cdf_gap_integral(ref, comp, weights), dtype=STANDARD_PRECISION)


def _normalized_histograms(
    samples: DeviceSamples,
    n_bins: int = 100,
) -> tuple[NDArray[EXTENDED_PRECISION], NDArray[EXTENDED_PRECISION]]:
    """The `(p, q)` probability histograms, `(dim, n_bins)` each.

    Both share one binning per dimension, so the divergences below are
    comparable across dimensions: `n_bins` uniform bins over the combined
    range. `weights` reweights `comp` only, and an all-zero histogram is left
    unnormalized rather than divided by zero.
    """
    ref, comp, weights = samples
    edges: JaxArray = jnp.asarray(a=_bin_edges(ref, comp, n_bins))
    h_ref, h_comp = _histogram_kernel(ref, comp, weights, edges)
    return _normalize(counts=h_ref), _normalize(counts=h_comp)


def _relative_entropy(
    x: NDArray[EXTENDED_PRECISION], m: NDArray[EXTENDED_PRECISION]
) -> NDArray[EXTENDED_PRECISION]:
    """`sum_i x_i log(x_i / m_i)` per row

    `rel_entr(0, m)` is 0, not `0 * log(0/m)`. Here `m` is a mean of `x` and
    another distribution, so it can only vanish where `x` does too, and the
    mask that supplies the 0 also keeps the division away from it.
    """
    positive: NDArray[np.bool] = x > 0
    ratio: NDArray[EXTENDED_PRECISION] = np.divide(
        x, m, out=np.ones_like(a=x), where=positive
    )
    return np.sum(a=np.where(positive, x * np.log(ratio), 0.0), axis=1)


def _js_from_histograms(
    p: NDArray[EXTENDED_PRECISION], q: NDArray[EXTENDED_PRECISION]
) -> NDArray[EXTENDED_PRECISION]:
    """Jensen-Shannon divergence per row: the square of the JS *distance*.

    `(D(p || m) + D(q || m)) / 2` with `m` the midpoint mixture, in nats --
    what `scipy.spatial.distance.jensenshannon(p, q) ** 2` returns, which
    `tests/test_evaluate_metrics.py` asserts against rather than this module
    importing it. Vectorized over rows, because scipy's own `axis=` argument is
    missing from its type stubs and calling it row by row to get around that
    was the last thing here still reaching for scipy at all.

    Each row is divided by its own sum, exactly as scipy does, and that is the
    whole reason the division is not skipped as redundant: `_normalize` leaves
    a histogram with no mass unnormalized, and dividing it by a zero total is
    what turns it into the NaN an empty distribution deserves. A 0 there would
    read as "these two agree perfectly".
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        p_norm: NDArray[EXTENDED_PRECISION] = p / p.sum(axis=1, keepdims=True)
        q_norm: NDArray[EXTENDED_PRECISION] = q / q.sum(axis=1, keepdims=True)
    m: NDArray[EXTENDED_PRECISION] = (p_norm + q_norm) / 2
    return (_relative_entropy(p_norm, m) + _relative_entropy(q_norm, m)) / 2


def _triangular_from_histograms(
    p: NDArray[EXTENDED_PRECISION], q: NDArray[EXTENDED_PRECISION]
) -> NDArray[EXTENDED_PRECISION]:
    """Triangular discriminator (Vincze-LeCam divergence) per dimension.

    Delta(p,q) = sum (p_i - q_i)^2 / (p_i + q_i)

    The bin-width factor cancels analytically, so this works directly on
    normalized histograms. Unscaled, like the other two metrics: every display
    multiplies all three by `METRIC_DISPLAY_SCALE`.
    """
    denom: NDArray[EXTENDED_PRECISION] = p + q
    nonempty: NDArray[np.bool] = denom > 0
    diff: NDArray[EXTENDED_PRECISION] = p - q
    return np.sum(
        a=np.where(nonempty, diff**2 / np.where(nonempty, denom, 1.0), 0.0), axis=1
    )


def js_per_dim(
    samples: DeviceSamples,
    n_bins: int = 100,
) -> NDArray[EXTENDED_PRECISION]:
    """JS divergence (squared JS distance) per dimension."""
    return _js_from_histograms(*_normalized_histograms(samples, n_bins))


def triangular_per_dim(
    samples: DeviceSamples,
    n_bins: int = 100,
) -> NDArray[EXTENDED_PRECISION]:
    """Triangular discriminator (Vincze-LeCam divergence) per dimension."""
    return _triangular_from_histograms(*_normalized_histograms(samples, n_bins))


class MetricSet(NamedTuple):
    """Every metric `metrics.json` records, one entry per dimension.

    The field order is the order the keys are written in.
    """

    wasserstein: EventArray
    jensenshannon: NDArray[EXTENDED_PRECISION]
    triangular: NDArray[EXTENDED_PRECISION]


def metrics_per_dim(
    samples: DeviceSamples,
    n_bins: int = 100,
    *,
    marginal_weights: JaxArray | None = None,
) -> MetricSet:
    """All three metrics in one device pass.

    Optional (dim, n_mc) weights override the shared event weights for
    these one-dimensional comparisons.

    The two divergences read the *same* pair of histograms. Called through
    `js_per_dim` and `triangular_per_dim` they would each build their own,
    which is two identical scatters over the full sample for two reductions
    over `dim x n_bins` values -- the reason `evaluate_run` goes through here
    and the single-metric helpers stay for the callers that want one number.
    """
    ref, comp, weights = samples
    edges: JaxArray = jnp.asarray(_bin_edges(ref, comp, n_bins))
    if marginal_weights is not None:
        weights = marginal_weights
    distance, h_ref, h_comp = _metrics_kernel(ref, comp, weights, edges)
    p: NDArray[EXTENDED_PRECISION] = _normalize(counts=h_ref)
    q: NDArray[EXTENDED_PRECISION] = _normalize(counts=h_comp)
    return MetricSet(
        wasserstein=np.asarray(a=distance, dtype=STANDARD_PRECISION),
        jensenshannon=_js_from_histograms(p, q),
        triangular=_triangular_from_histograms(p, q),
    )


SLICED_PROJECTIONS: Final[int] = 128
"""Random directions the sliced Wasserstein distance averages over.

The estimate carries Monte-Carlo error from the finite set of directions, but
every number in every metrics file is taken over the *same* directions -- one
seed, one count -- so before/after and Deconvolve/IBU/OmniFold differences are paired
comparisons and that error largely cancels out of them. `benchmarks/sliced.py`
repeats over seeds when the spread itself is the question.
"""


SLICED_SEED: Final[int] = 0
"""Seed for the projection directions; fixed so every file shares them."""


# Projections per device dispatch. Each one sorts a pooled `(2n,)` column, so
# all 128 at once on a 200k-event test split is a few hundred MB of sort
# scratch; a block bounds it, and a fixed block is one compile.
_SLICED_BLOCK: Final[int] = 32


def _sliced_directions(
    dim: int, n_projections: int = SLICED_PROJECTIONS, seed: int = SLICED_SEED
) -> EventArray:
    """`(dim, n_projections)` unit vectors drawn uniformly on the sphere.

    Drawn on the host, in float64, exactly as `benchmarks/sliced.py` draws
    them -- the same seed gives the same directions, which is what lets the
    test suite hold this device port against that float64 reference.
    """
    raw: NDArray[EXTENDED_PRECISION] = (
        np.random.default_rng(seed)
        .normal(size=(n_projections, dim))
        .astype(EXTENDED_PRECISION)
    )
    unit: NDArray[EXTENDED_PRECISION] = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    return unit.T.astype(STANDARD_PRECISION)


@jax.jit
def _projected_w1(
    ref: JaxArray, comp: JaxArray, weights: JaxArray, directions: JaxArray
) -> JaxArray:
    """1D Wasserstein distance along each column of `directions`.

    `HIGHEST`, because XLA's default float32 matmul on an A100 is TF32 -- a
    10-bit input mantissa -- which would put a ~1e-3 relative error into every
    projected coordinate before the distance is even taken.
    """
    return _cdf_gap_integral(
        jnp.matmul(ref, directions, precision=jax.lax.Precision.HIGHEST),
        jnp.matmul(comp, directions, precision=jax.lax.Precision.HIGHEST),
        weights,
    )


def _sliced_wasserstein(
    samples: DeviceSamples,
    n_projections: int = SLICED_PROJECTIONS,
    seed: int = SLICED_SEED,
) -> STANDARD_PRECISION:
    """Mean 1D Wasserstein distance over random directions on the sphere.

    Axis-aligned Wasserstein is the special case where the directions are the
    basis vectors; drawing them on the sphere is what makes this see the
    off-diagonal structure the per-dimension metrics cannot.

    Both samples are standardized by the *reference's* per-axis mean and
    standard deviation first. Without it, whichever observable carries the
    largest numerical scale dominates every projection and the metric quietly
    becomes a measurement of that one axis. The result is therefore in units of
    the reference's standard deviations, not comparable to the raw per-axis
    distances -- improvement percentages are the cross-metric comparison.

    `weights` reweights `comp` only, as everywhere else in this module. The
    per-direction distances are averaged on the host.
    """
    ref, comp, weights = samples
    centre: JaxArray = jnp.mean(a=ref, axis=0)
    spread: JaxArray = jnp.std(a=ref, axis=0)
    scale: JaxArray = jnp.where(spread > 0, spread, 1.0)
    ref_std: JaxArray = (ref - centre) / scale
    comp_std: JaxArray = (comp - centre) / scale

    directions: EventArray = _sliced_directions(ref.shape[1], n_projections, seed)
    distances: list[EventArray] = [
        np.asarray(
            a=_projected_w1(
                ref_std,
                comp_std,
                weights,
                jnp.asarray(directions[:, start : start + _SLICED_BLOCK]),
            ),
            dtype=STANDARD_PRECISION,
        )
        for start in range(0, n_projections, _SLICED_BLOCK)
    ]
    return np.mean(a=np.concatenate(distances), dtype=STANDARD_PRECISION)


def joint_entry(samples: DeviceSamples) -> JointMetricRecord:
    """One level's record under `metrics.json`'s `JOINT_METRICS_KEY`.

    Shared with the baselines, so every method is scored over the same
    directions.
    """
    was = _sliced_wasserstein(samples.unweighted())
    now = _sliced_wasserstein(samples)
    pct = improvement(before=was, after=now)
    return {
        "sliced_wasserstein_before": float(was),
        "sliced_wasserstein_after": float(now),
        "sliced_wasserstein_improvement_pct": float(pct),
    }


def metric_entry(before: MetricSet, after: MetricSet, index: int) -> MetricRecord:
    """One variable's row of `metrics.json`, in `MetricSet` field order.

    Keep NumPy scalars through the calculation, then emit JSON numbers.
    """
    entry: dict[str, float] = {}
    for name, was_all, now_all in zip(MetricSet._fields, before, after, strict=True):
        was = was_all[index]
        now = now_all[index]
        pct = improvement(before=was, after=now)
        entry[f"{name}_before"] = float(was)
        entry[f"{name}_after"] = float(now)
        entry[f"{name}_improvement_pct"] = float(pct)
    return cast("MetricRecord", entry)


def improvement(
    before: STANDARD_PRECISION | EXTENDED_PRECISION,
    after: STANDARD_PRECISION | EXTENDED_PRECISION,
) -> EXTENDED_PRECISION:
    """Compute the ratio in extended precision before subtracting it from one.

    Nearly equal scores can lose significant digits if the ratio rounds early.
    """
    if before > 0:
        return (1 - EXTENDED_PRECISION(after) / EXTENDED_PRECISION(before)) * 100
    return EXTENDED_PRECISION(0)
