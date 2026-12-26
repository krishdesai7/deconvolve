# Pyrefly checks the array shapes here; ty cannot parse them.
# ty: ignore[invalid-type-form]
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

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..coretypes import EXTENDED_PRECISION, STANDARD_PRECISION

if TYPE_CHECKING:
    from typing import Any, Final, Self

    from jax import Array
    from shape_extensions import Int, IntVar
    from typing_extensions import TypeIs

    from ..coretypes import JointMetricRecord, MetricRecord

    # The JAX jit stub erases symbolic dimensions at call sites. These
    # kernels have the same call signature before and after compilation.
    def _jit[F](fn: F, /) -> F: ...
else:
    _jit = jax.jit


# N and M count reference and comparison events, D counts observables.
# IBU supplies one row per observable instead of a shared event vector.
type _Weights[M: IntVar, D: IntVar] = Array[[M]] | Array[[D, M]]


# E bin edges define E - 1 bins. Sorting pools both event populations.
type _Bins[E: IntVar] = Array[[E - 1]]  # ty: ignore[unsupported-operator]
type _Counts[D: IntVar, E: IntVar] = Array[[D, E - 1]]  # ty: ignore[unsupported-operator]
type _Pooled[N: IntVar, M: IntVar, D: IntVar] = Array[[N + M, D]]  # ty: ignore[unsupported-operator]

# Host results retain both the dimension and the NumPy precision.
type _Vector[D: IntVar, T: np.generic] = np.ndarray[
    tuple[Int[D]], np.dtype[T]  # ty: ignore[invalid-type-arguments]
]
type _Matrix[R: IntVar, C: IntVar, T: np.generic] = np.ndarray[
    tuple[Int[R], Int[C]], np.dtype[T]  # ty: ignore[invalid-type-arguments]
]
type _Masses[D: IntVar, B: IntVar] = _Matrix[D, B, EXTENDED_PRECISION]
type _Sample[N: IntVar, D: IntVar] = (
    _Vector[N, STANDARD_PRECISION] | _Matrix[N, D, STANDARD_PRECISION]
)


class DeviceSamples[N: IntVar, M: IntVar, D: IntVar](NamedTuple):
    """A weighted comparison on device: what every metric below scores.

    Built once per pair of samples with `from_host`, then passed to as many
    metrics as are wanted, so the events are uploaded once however many scores
    are taken of them. The samples share a feature count but may differ in
    length. Only `comp` is reweighted, with one weight per event.
    """

    ref: Array[[N, D]]
    comp: Array[[M, D]]
    weights: Array[[M]]

    @classmethod
    def from_host[R: IntVar, C: IntVar, F: IntVar](
        cls: type[DeviceSamples[R, C, F]],
        ref: _Sample[R, F],
        comp: _Sample[C, F],
        weights: _Vector[C, STANDARD_PRECISION] | None = None,
    ) -> DeviceSamples[R, C, F]:
        """Upload both samples, treating a pair of flat arrays as one feature."""
        if ref.ndim != comp.ndim:
            raise ValueError(
                f"ref and comp must have the same rank; got {ref.ndim} and {comp.ndim}"
            )
        if ref.ndim == 1:
            ref, comp = ref.reshape(-1, 1), comp.reshape(-1, 1)
        comparison: Array[[C, F]] = jnp.asarray(a=comp)
        return cls(
            ref=jnp.asarray(a=ref),
            comp=comparison,
            weights=_unit_weights(comparison)
            if weights is None
            else jnp.asarray(a=weights),
        )

    def unweighted(self) -> Self:
        """The same events before reweighting, without uploading them again."""
        return self._replace(weights=_unit_weights(self.comp))


def _unit_weights[M: IntVar, D: IntVar](events: Array[[M, D]], /) -> Array[[M]]:
    """Unweighted is `weights = 1`, not a separate branch.

    A `None` would be a different trace and so a second XLA compile of every
    kernel below, for a multiplication by one.
    """
    return jnp.ones(shape=(events.shape[0],), dtype=STANDARD_PRECISION)


def _bin_edges[N: IntVar, M: IntVar, D: IntVar](
    ref: Array[[N, D]], comp: Array[[M, D]], n_bins: int
) -> _Matrix[D, Any, STANDARD_PRECISION]:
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
    lo: _Vector[D, STANDARD_PRECISION] = np.asarray(
        a=jnp.minimum(ref.min(axis=0), comp.min(axis=0)), dtype=STANDARD_PRECISION
    )
    hi: _Vector[D, STANDARD_PRECISION] = np.asarray(
        a=jnp.maximum(ref.max(axis=0), comp.max(axis=0)), dtype=STANDARD_PRECISION
    )
    return np.linspace(
        start=lo, stop=hi, num=n_bins + 1, axis=-1, dtype=STANDARD_PRECISION
    )


def _counts[M: IntVar, D: IntVar, E: IntVar](
    x: Array[[M, D]], edges: Array[[D, E]], weights: _Weights[M, D]
) -> _Counts[D, E]:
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

    def one_column(col: Array[[M]], col_edges: Array[[E]], w: Array[[M]]) -> _Bins[E]:
        mean_weight: Array[[]] = jnp.mean(a=w)
        residuals: Array[[M]] = w - mean_weight
        index: Array[[M]] = jnp.clip(
            jnp.searchsorted(a=col_edges, v=col, side="right") - 1,
            min=0,
            max=n_bins - 1,
        )
        empty: _Bins[E] = jnp.zeros(shape=(n_bins,), dtype=STANDARD_PRECISION)
        count: _Bins[E] = empty.at[index].add(values=jnp.ones_like(a=residuals))
        residual: _Bins[E] = empty.at[index].add(values=residuals)
        return count * mean_weight + residual

    # Map the rows of IBU weights alongside the columns of x.
    weight_axis = None if _shared_weights(weights) else 0
    counts: _Counts[D, E] = jax.vmap(one_column, in_axes=(1, 0, weight_axis))(
        x, edges, weights
    )
    return counts


def _shared_weights[M: IntVar, D: IntVar](
    weights: _Weights[M, D],
) -> TypeIs[Array[[M]]]:
    return weights.ndim == 1


def _cdf_gap_integral[N: IntVar, M: IntVar, D: IntVar](
    ref: Array[[N, D]], comp: Array[[M, D]], weights: _Weights[M, D]
) -> Array[[D]]:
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
    w = weights[:, None] if _shared_weights(weights) else weights.T
    signed = jnp.concatenate(
        arrays=[
            jnp.full(
                shape=(n, w.shape[1]), fill_value=1.0 / n, dtype=STANDARD_PRECISION
            ),
            -w / jnp.sum(a=w, axis=0),
        ]
    )
    pooled: _Pooled[N, M, D] = jnp.concatenate([ref, comp], axis=0)
    order: _Pooled[N, M, D] = jnp.argsort(a=pooled, axis=0)
    values: _Pooled[N, M, D] = jnp.take_along_axis(arr=pooled, indices=order, axis=0)
    gap: _Pooled[N, M, D] = jnp.cumsum(
        a=jnp.take_along_axis(arr=signed, indices=order, axis=0),
        axis=0,
    )
    return jnp.sum(a=jnp.abs(gap[:-1]) * jnp.diff(a=values, axis=0), axis=0)


@_jit
def _histogram_kernel[N: IntVar, M: IntVar, D: IntVar, E: IntVar](
    ref: Array[[N, D]],
    comp: Array[[M, D]],
    weights: _Weights[M, D],
    edges: Array[[D, E]],
) -> tuple[_Counts[D, E], _Counts[D, E]]:
    return _counts(ref, edges, weights=_unit_weights(ref)), _counts(
        comp, edges, weights
    )


@_jit
def _metrics_kernel[N: IntVar, M: IntVar, D: IntVar, E: IntVar](
    ref: Array[[N, D]],
    comp: Array[[M, D]],
    weights: _Weights[M, D],
    edges: Array[[D, E]],
) -> tuple[Array[[D]], _Counts[D, E], _Counts[D, E]]:
    return (
        _cdf_gap_integral(ref, comp, weights),
        _counts(ref, edges, weights=_unit_weights(ref)),
        _counts(comp, edges, weights),
    )


def _normalize[D: IntVar, B: IntVar](
    counts: Array[[D, B]],
) -> _Masses[D, B]:
    """Bin counts to probability masses, on the host in `EXTENDED_PRECISION`.

    The counts come back from device in float32, the dtype the scatter that
    produced them sums in. They are widened here because the divergences
    downstream cancel: close to agreement the terms of the JS sum are first
    order in `p - q` while the sum is second order, so float32 rounding of the
    terms would swamp a small divergence. An all-zero histogram is left
    unnormalized rather than divided by zero.
    """
    dense: _Masses[D, B] = np.asarray(a=counts, dtype=EXTENDED_PRECISION)
    total = dense.sum(axis=1, keepdims=True)
    return dense / np.where(total > 0, total, 1.0)


def wd_per_dim[N: IntVar, M: IntVar, D: IntVar](
    samples: DeviceSamples[N, M, D],
) -> _Vector[D, STANDARD_PRECISION]:
    """1D Wasserstein distance per dimension.

    `weights` reweights `comp` only, and is normalized, so scaling all of them
    by a constant cannot change a distance.
    """
    ref, comp, weights = samples
    return np.asarray(a=_cdf_gap_integral(ref, comp, weights), dtype=STANDARD_PRECISION)


def _normalized_histograms[N: IntVar, M: IntVar, D: IntVar](
    samples: DeviceSamples[N, M, D],
    n_bins: int = 100,
) -> tuple[_Masses[D, Any], _Masses[D, Any]]:
    """The `(p, q)` probability histograms, `(dim, n_bins)` each.

    Both share one binning per dimension, so the divergences below are
    comparable across dimensions: `n_bins` uniform bins over the combined
    range. `weights` reweights `comp` only, and an all-zero histogram is left
    unnormalized rather than divided by zero.
    """
    ref, comp, weights = samples
    edges: Array[[D, int]] = jnp.asarray(a=_bin_edges(ref, comp, n_bins))
    h_ref, h_comp = _histogram_kernel(ref, comp, weights, edges)
    return _normalize(counts=h_ref), _normalize(counts=h_comp)


def _relative_entropy[D: IntVar, B: IntVar](
    x: _Masses[D, B], m: _Masses[D, B]
) -> _Vector[D, EXTENDED_PRECISION]:
    """`sum_i x_i log(x_i / m_i)` per row

    `rel_entr(0, m)` is 0, not `0 * log(0/m)`. Here `m` is a mean of `x` and
    another distribution, so it can only vanish where `x` does too, and the
    mask that supplies the 0 also keeps the division away from it.
    """
    positive: _Matrix[D, B, np.bool] = x > 0
    ratio: _Masses[D, B] = np.divide(x, m, out=np.ones_like(a=x), where=positive)
    return np.sum(a=np.where(positive, x * np.log(ratio), 0.0), axis=1)


def _js_from_histograms[D: IntVar, B: IntVar](
    p: _Masses[D, B], q: _Masses[D, B]
) -> _Vector[D, EXTENDED_PRECISION]:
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
        p_norm: _Masses[D, B] = p / p.sum(axis=1, keepdims=True)
        q_norm: _Masses[D, B] = q / q.sum(axis=1, keepdims=True)
    m: _Masses[D, B] = (p_norm + q_norm) / 2
    return (_relative_entropy(p_norm, m) + _relative_entropy(q_norm, m)) / 2


def _triangular_from_histograms[D: IntVar, B: IntVar](
    p: _Masses[D, B], q: _Masses[D, B]
) -> _Vector[D, EXTENDED_PRECISION]:
    """Triangular discriminator (Vincze-LeCam divergence) per dimension.

    Delta(p,q) = sum (p_i - q_i)^2 / (p_i + q_i)

    The bin-width factor cancels analytically, so this works directly on
    normalized histograms. Unscaled, like the other two metrics: every display
    multiplies all three by `METRIC_DISPLAY_SCALE`.
    """
    denom: _Masses[D, B] = p + q
    nonempty: _Matrix[D, B, np.bool] = denom > 0
    diff: _Masses[D, B] = p - q
    return np.sum(
        a=np.where(nonempty, diff**2 / np.where(nonempty, denom, 1.0), 0.0), axis=1
    )


def js_per_dim[N: IntVar, M: IntVar, D: IntVar](
    samples: DeviceSamples[N, M, D],
    n_bins: int = 100,
) -> _Vector[D, EXTENDED_PRECISION]:
    """JS divergence (squared JS distance) per dimension."""
    return _js_from_histograms(*_normalized_histograms(samples, n_bins))


def triangular_per_dim[N: IntVar, M: IntVar, D: IntVar](
    samples: DeviceSamples[N, M, D],
    n_bins: int = 100,
) -> _Vector[D, EXTENDED_PRECISION]:
    """Triangular discriminator (Vincze-LeCam divergence) per dimension."""
    return _triangular_from_histograms(*_normalized_histograms(samples, n_bins))


class MetricSet[D: IntVar](NamedTuple):
    """Every metric `metrics.json` records, one entry per dimension.

    The field order is the order the keys are written in.
    """

    wasserstein: _Vector[D, STANDARD_PRECISION]
    jensenshannon: _Vector[D, EXTENDED_PRECISION]
    triangular: _Vector[D, EXTENDED_PRECISION]


def metrics_per_dim[N: IntVar, M: IntVar, D: IntVar](
    samples: DeviceSamples[N, M, D],
    n_bins: int = 100,
    *,
    marginal_weights: Array[[D, M]] | None = None,
) -> MetricSet[D]:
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
    edges: Array[[D, int]] = jnp.asarray(_bin_edges(ref, comp, n_bins))
    distance, h_ref, h_comp = _metrics_kernel(
        ref, comp, weights if marginal_weights is None else marginal_weights, edges
    )
    p = _normalize(counts=h_ref)
    q = _normalize(counts=h_comp)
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


# Projections per device dispatch. Each sorts a pooled `(n + m,)` column, so
# all 128 at once on a 200k-event test split is a few hundred MB of sort
# scratch; a block bounds it, and a fixed block is one compile.
_SLICED_BLOCK: Final[int] = 32


def _sliced_directions[D: IntVar](
    dim: Int[D], n_projections: int = SLICED_PROJECTIONS, seed: int = SLICED_SEED
) -> _Matrix[D, Any, STANDARD_PRECISION]:
    """`(dim, n_projections)` unit vectors drawn uniformly on the sphere.

    Drawn on the host, in float64, exactly as `benchmarks/sliced.py` draws
    them -- the same seed gives the same directions, which is what lets the
    test suite hold this device port against that float64 reference.
    """
    raw: _Matrix[Any, D, EXTENDED_PRECISION] = (
        np.random.default_rng(seed)  # ty: ignore[no-matching-overload]
        .normal(size=(n_projections, dim))
        .astype(EXTENDED_PRECISION)
    )
    unit: _Matrix[Any, D, EXTENDED_PRECISION] = raw / np.linalg.norm(
        raw, axis=1, keepdims=True
    )
    return unit.T.astype(STANDARD_PRECISION)


@_jit
def _projected_w1[N: IntVar, M: IntVar, D: IntVar, P: IntVar](
    ref: Array[[N, D]],
    comp: Array[[M, D]],
    weights: Array[[M]],
    directions: Array[[D, P]],
) -> Array[[P]]:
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


def _sliced_wasserstein[N: IntVar, M: IntVar, D: IntVar](
    samples: DeviceSamples[N, M, D],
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
    centre: Array[[D]] = jnp.mean(a=ref, axis=0)
    spread: Array[[D]] = jnp.std(a=ref, axis=0)
    scale: Array[[D]] = jnp.where(spread > 0, spread, 1.0)
    ref_std: Array[[N, D]] = (ref - centre) / scale
    comp_std: Array[[M, D]] = (comp - centre) / scale

    directions = _sliced_directions(ref.shape[1], n_projections, seed)
    distances: list[_Vector[Any, STANDARD_PRECISION]] = [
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


def joint_entry[N: IntVar, M: IntVar, D: IntVar](
    samples: DeviceSamples[N, M, D],
) -> JointMetricRecord:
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


def metric_entry[D: IntVar](
    before: MetricSet[D], after: MetricSet[D], index: int
) -> MetricRecord:
    """One variable's row of `metrics.json`, in `MetricSet` field order.

    Keep NumPy scalars through the calculation, then emit JSON numbers.
    """
    wd_before, wd_after = before.wasserstein[index], after.wasserstein[index]
    js_before, js_after = before.jensenshannon[index], after.jensenshannon[index]
    tri_before, tri_after = before.triangular[index], after.triangular[index]
    return {
        "wasserstein_before": float(wd_before),
        "wasserstein_after": float(wd_after),
        "wasserstein_improvement_pct": float(improvement(wd_before, wd_after)),
        "jensenshannon_before": float(js_before),
        "jensenshannon_after": float(js_after),
        "jensenshannon_improvement_pct": float(improvement(js_before, js_after)),
        "triangular_before": float(tri_before),
        "triangular_after": float(tri_after),
        "triangular_improvement_pct": float(improvement(tri_before, tri_after)),
    }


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
