"""The distance metrics, each scored on device from one `DeviceSamples`.

Per-dimension 1D Wasserstein distance, Jensen-Shannon divergence and VLC divergence,
plus one joint sliced Wasserstein distance, because every per-dimension metric is blind
to correlations: samples with identical marginals and different joint structure score
identically on all of them.

The reductions over the full sample happen in STD_PREC. Each is arranged so its error is
relative to the answer rather than to the largest intermediate. The Wasserstein distance
stays in `STD_PREC`. The two divergences sum terms that nearly cancel when histograms
agree, so they are taken from the histograms in `EXT_PREC`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from ..coretypes import EXT_PREC, STD_PREC, MetricRecord

if TYPE_CHECKING:
    from typing import Final

    from jax import Array as JaxArray
    from numpy.typing import NDArray

    from ..coretypes import EventArray, JointMetricRecord


def _as_columns(ref: EventArray, comp: EventArray) -> tuple[EventArray, EventArray]:
    """Both samples as `(n, dim)`, so every kernel below is one shape. A flat 1D sample
    is one feature, not `dim` scalar features, so it becomes a single column.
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

    Built once per pair of samples with `from_host`, then passed to as many metrics as
    are wanted, so the events are uploaded once however many scores are taken of them.
    `ref` and `comp` are `(n, dim)`; `weights` has one entry per event of `comp`, the
    only side that is reweighted.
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
    """Unweighted is `weights = 1`."""
    return jnp.ones(shape=(n,), dtype=STD_PREC)


def _bin_edges(ref: JaxArray, comp: JaxArray, n_bins: int) -> EventArray:
    """`(dim, n_bins + 1)` uniform edges over each dimension's combined range.

    Built on the host with `np.linspace` rather than on device, because both histograms
    have to agree on the edges and `lo + (hi - lo) * t` rounds differently in the last
    ulp, enough to drop a value sitting on a boundary into the neighbouring bin. Only
    the `2 x dim` extrema cross back to get them. They come back at **`STD_PREC`**: at
    the float32 pin JAX truncates a float64 array on its way into a traced function, so
    float64 edges would be re-rounded at that boundary and the bin values land in would
    stop matching the edges the host computed.
    """
    lo: EventArray = np.asarray(
        a=jnp.minimum(ref.min(axis=0), comp.min(axis=0)), dtype=STD_PREC
    )
    hi: EventArray = np.asarray(
        a=jnp.maximum(ref.max(axis=0), comp.max(axis=0)), dtype=STD_PREC
    )
    return np.linspace(start=lo, stop=hi, num=n_bins + 1, axis=-1, dtype=STD_PREC)


def _counts(x: JaxArray, edges: JaxArray, weights: JaxArray) -> JaxArray:
    """Weighted bin counts per column, `(dim, n_bins)`.

    `searchsorted(..., "right") - 1` reproduces `np.histogram`'s placement against
    explicit edges; the clip is its closed last bin, which is where the maxima land.

    The weights are **centered before they are scattered**, and the mean added back
    through the exact count. Scattering them raw would sum ~200 values of magnitude ~1
    per bin in float32; centering leaves the scatter summing residuals instead, an order
    of magnitude smaller, while the integer count it is added back to is exact in
    float32 out to 2**24, far above any sample this runs on. Measured against float64,
    this lands the JS divergence within 9e-9, the difference between reaching the sixth
    decimal `metrics.json` prints and not.

    The mean is itself a float32 reduction and carries its own error, which does not
    matter: it multiplies every bin of the column by the same factor, and `_normalize`
    divides it straight back out.

    **The scatter is not deterministic on a GPU.** Many events share a bin, so
    `.at[].add` accumulates atomically and summation order varies between passes: two
    calls of this function on identical input return counts differing in ~4e-8 relative
    on a JS divergence downstream. The alternatives are a sorted segment-sum or one-hot
    matmul over the full sample, real cost for a reduction that is currently free but it
    means nothing may assume two histograms of the same data are bit-identical.
    """
    n_bins: int = edges.shape[1] - 1
    mean_weight: JaxArray = jnp.mean(a=weights)
    residuals: JaxArray = weights - mean_weight

    def one_column(col: JaxArray, col_edges: JaxArray) -> JaxArray:
        index: JaxArray = jnp.clip(
            jnp.searchsorted(a=col_edges, v=col, side="right") - 1,
            min=0,
            max=n_bins - 1,
        )
        empty: JaxArray = jnp.zeros(shape=(n_bins,), dtype=STD_PREC)
        count: JaxArray = empty.at[index].add(values=jnp.ones_like(a=residuals))
        residual: JaxArray = empty.at[index].add(values=residuals)
        return count * mean_weight + residual

    # arguments must be positional, not keyword, for vmap
    counts: JaxArray = jax.vmap(one_column, in_axes=(1, 0))(x, edges)
    return counts


def _cdf_gap_integral(ref: JaxArray, comp: JaxArray, weights: JaxArray) -> JaxArray:
    """`integral |F_ref - F_comp| dt` per column: the 1D Wasserstein-1 distance.

    Sort the pooled values, accumulate the two sides' normalized weights into step CDFs,
    integrate the gap, vectorized over columns so one dispatch does every dimension.
    The agreement is asserted against scipy in `tests/test_evaluate_metrics.py`.

    The two CDFs are *never* accumulated separately. Each climbs to 1 while their
    difference stays at the order of the distance being measured, so subtracting them a
    afterwards cancels away most of a STD_PREC mantissa. Cumulatively summing the signed
    weights instead keeps the running value at the size of the answer, which makes the
    STD_PREC error relative to it rather than to 1, and costs one scan instead of two.
    """
    n: int = ref.shape[0]
    signed: JaxArray = jnp.concatenate(
        arrays=[
            jnp.full(shape=(n,), fill_value=1.0 / n, dtype=STD_PREC),
            -weights / jnp.sum(a=weights),
        ]
    )
    pooled: JaxArray = jnp.concatenate(arrays=[ref, comp], axis=0)
    order: JaxArray = jnp.argsort(a=pooled, axis=0)
    values: JaxArray = jnp.take_along_axis(arr=pooled, indices=order, axis=0)
    gap: JaxArray = jnp.cumsum(
        a=jnp.take_along_axis(
            arr=jnp.broadcast_to(signed[:, None], pooled.shape), indices=order, axis=0
        ),
        axis=0,
    )
    return jnp.sum(a=jnp.abs(gap[:-1]) * jnp.diff(a=values, axis=0), axis=0)


@jax.jit
def _histogram_kernel(
    ref: JaxArray, comp: JaxArray, weights: JaxArray, edges: JaxArray
) -> tuple[JaxArray, JaxArray]:
    ones: JaxArray = jnp.ones(shape=(ref.shape[0],), dtype=STD_PREC)
    return _counts(ref, edges, weights=ones), _counts(comp, edges, weights)


@jax.jit
def _metrics_kernel(
    ref: JaxArray, comp: JaxArray, weights: JaxArray, edges: JaxArray
) -> tuple[JaxArray, JaxArray, JaxArray]:
    ones: JaxArray = jnp.ones(shape=(ref.shape[0],), dtype=STD_PREC)
    return (
        _cdf_gap_integral(ref, comp, weights),
        _counts(ref, edges, weights=ones),
        _counts(comp, edges, weights),
    )


def _normalize(counts: JaxArray) -> NDArray[EXT_PREC]:
    """Bin counts to probability masses, on the host in `EXT_PREC`.

    The counts come back from device in STD_PREC, the dtype the scatter that produced
    them sums in. They are widened here because the divergences downstream cancel: close
    to agreement the terms of the JS sum are first order in `p - q` while the sum is
    second order, so STD_PREC rounding of the terms would swamp a small divergence. An
    all-zero histogram is left unnormalized rather than divided by zero.
    """
    dense: NDArray[EXT_PREC] = np.asarray(a=counts, dtype=EXT_PREC)
    total: NDArray[EXT_PREC] = dense.sum(axis=1, keepdims=True)
    return dense / np.where(total > 0, total, 1.0)


def wd_per_dim(
    samples: DeviceSamples,
) -> EventArray:
    """1D Wasserstein distance per dimension.

    `weights` reweights `comp` only, and is normalized, so scaling all of them
    by a constant cannot change a distance.
    """
    ref, comp, weights = samples
    return np.asarray(a=_cdf_gap_integral(ref, comp, weights), dtype=STD_PREC)


def _normalized_histograms(
    samples: DeviceSamples,
    n_bins: int = 100,
) -> tuple[NDArray[EXT_PREC], NDArray[EXT_PREC]]:
    """The `(p, q)` probability histograms, `(dim, n_bins)` each.

    Both share one binning per dimension, so the divergences below are comparable across
    dimensions: `n_bins` uniform bins over combined range. `weights` reweights `comp`
    only, and an all-zero histogram is left unnormalized rather than divided by zero.
    """
    ref, comp, weights = samples
    edges: JaxArray = jnp.asarray(a=_bin_edges(ref, comp, n_bins))
    h_ref, h_comp = _histogram_kernel(ref, comp, weights, edges)
    return _normalize(counts=h_ref), _normalize(counts=h_comp)


def _relative_entropy(x: NDArray[EXT_PREC], m: NDArray[EXT_PREC]) -> NDArray[EXT_PREC]:
    """`sum_i x_i log(x_i / m_i)` per row

    `rel_entr(0, m)` is 0, not `0 * log(0/m)`. Here `m` is a mean of `x` and another
    distribution, so it can only vanish where `x` does too, and the mask that supplies
    the 0 also keeps the division away from it.
    """
    positive: NDArray[np.bool] = x > 0
    ratio: NDArray[EXT_PREC] = np.divide(x, m, out=np.ones_like(a=x), where=positive)
    return np.sum(a=np.where(positive, x * np.log(ratio), 0.0), axis=1)


def _js_from_histograms(
    p: NDArray[EXT_PREC], q: NDArray[EXT_PREC]
) -> NDArray[EXT_PREC]:
    """Jensen-Shannon divergence per row: the square of the JS *distance*.

    `(D(p || m) + D(q || m)) / 2` with `m` the midpoint mixture, in nats. Agreement with
    `scipy.spatial.distance.jensenshannon(p, q)**2` in `tests/test_evaluate_metrics.py`.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        p_norm: NDArray[EXT_PREC] = p / p.sum(axis=1, keepdims=True)
        q_norm: NDArray[EXT_PREC] = q / q.sum(axis=1, keepdims=True)
    m: NDArray[EXT_PREC] = (p_norm + q_norm) / 2
    return (_relative_entropy(p_norm, m) + _relative_entropy(q_norm, m)) / 2


def _triangular_from_histograms(
    p: NDArray[EXT_PREC], q: NDArray[EXT_PREC]
) -> NDArray[EXT_PREC]:
    """Triangular discriminator (Vincze-LeCam divergence) per dimension.

    Delta(p,q) = sum (p_i - q_i)^2 / (p_i + q_i)

    The bin-width cancels analytically, so this works directly on normalized histograms.
    """
    denom: NDArray[EXT_PREC] = p + q
    nonempty: NDArray[np.bool] = denom > 0
    diff: NDArray[EXT_PREC] = p - q
    return np.sum(
        a=np.where(nonempty, diff**2 / np.where(nonempty, denom, 1.0), 0.0), axis=1
    )


def js_per_dim(
    samples: DeviceSamples,
    n_bins: int = 100,
) -> NDArray[EXT_PREC]:
    """JS divergence (squared JS distance) per dimension."""
    return _js_from_histograms(*_normalized_histograms(samples, n_bins))


def triangular_per_dim(
    samples: DeviceSamples,
    n_bins: int = 100,
) -> NDArray[EXT_PREC]:
    """Triangular discriminator (Vincze-LeCam divergence) per dimension."""
    return _triangular_from_histograms(*_normalized_histograms(samples, n_bins))


class MetricSet(NamedTuple):
    """Every score `metrics.json` records, one entry per dimension."""

    wasserstein: EventArray
    jensenshannon: NDArray[EXT_PREC]
    triangular: NDArray[EXT_PREC]


def metrics_per_dim(
    samples: DeviceSamples,
    n_bins: int = 100,
) -> MetricSet:
    """All three metrics in one device pass."""
    ref, comp, weights = samples
    edges: JaxArray = jnp.asarray(_bin_edges(ref, comp, n_bins))
    distance, h_ref, h_comp = _metrics_kernel(ref, comp, weights, edges)
    p: NDArray[EXT_PREC] = _normalize(counts=h_ref)
    q: NDArray[EXT_PREC] = _normalize(counts=h_comp)
    return MetricSet(
        wasserstein=np.asarray(a=distance, dtype=STD_PREC),
        jensenshannon=_js_from_histograms(p, q),
        triangular=_triangular_from_histograms(p, q),
    )


"""Random directions the sliced Wasserstein distance averages over.

The estimate carries Monte-Carlo error from the finite set of directions, but every
other metric is computed over the *same* directions so before/after and Deconvolve/IBU/
OmniFold differences are paired comparisons and that error largely cancels out of them.
"""
SLICED_PROJECTIONS: Final = 128

"""Seed for the projection directions; fixed so every file shares them."""
SLICED_SEED: Final[int] = 0


# Projections per device dispatch. Each one sorts a pooled `(2n,)` column, so all 128 at
# once on a 200k-event test split is a few hundred MB of sort scratch; a block bounds it
_SLICED_BLOCK: Final[int] = 32


def _sliced_directions(
    dim: int, n_projections: int = SLICED_PROJECTIONS, seed: int = SLICED_SEED
) -> EventArray:
    """`(dim, n_projections)` unit vectors drawn uniformly on the sphere.

    Drawn on the host, in float64, exactly as `benchmarks/sliced.py` draws
    them -- the same seed gives the same directions, which is what lets the
    test suite hold this device port against that float64 reference.
    """
    raw: NDArray[EXT_PREC] = (
        np.random.default_rng(seed)
        .normal(size=(n_projections, dim))
        .astype(dtype=EXT_PREC)
    )
    unit: NDArray[EXT_PREC] = raw / np.linalg.norm(x=raw, axis=1, keepdims=True)
    return unit.T.astype(dtype=STD_PREC)


@jax.jit
def _projected_w1(
    ref: JaxArray, comp: JaxArray, weights: JaxArray, directions: JaxArray
) -> JaxArray:
    """1D Wasserstein distance along each column of `directions`.

    `HIGHEST`, because XLA's default float32 matmul on an A100 is TF32 which adds ~1e-3
    relative error into every projected coordinate before the distance is even taken.
    """
    return _cdf_gap_integral(
        jnp.matmul(a=ref, b=directions, precision=jax.lax.Precision.HIGHEST),
        jnp.matmul(a=comp, b=directions, precision=jax.lax.Precision.HIGHEST),
        weights,
    )


def _sliced_wasserstein(
    samples: DeviceSamples,
    n_projections: int = SLICED_PROJECTIONS,
    seed: int = SLICED_SEED,
) -> float:
    """Mean 1D Wasserstein distance over random directions on the sphere.

    Wasserstein is the special case where the directions are the basis vectors; drawing
    them on the sphere makes this see correlation structure the other metrics cannot.

    Both samples are standardized by the *reference's* per-axis mean and standard
    deviation first. Without it, whichever observable carries the largest numerical
    scale dominates every projection. The result is therefore in units of the
    reference's standard deviations, not comparable to the raw per-axis distances.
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
                jnp.asarray(a=directions[:, start : start + _SLICED_BLOCK]),
            ),
            dtype=STD_PREC,
        )
        for start in range(0, n_projections, _SLICED_BLOCK)
    ]
    return float(np.mean(a=np.concatenate(distances)))


def joint_entry(samples: DeviceSamples) -> JointMetricRecord:
    """One level's record under `metrics.json`'s `JOINT_METRICS_KEY`."""
    was: float = _sliced_wasserstein(samples=samples.unweighted())
    now: float = _sliced_wasserstein(samples)
    return {
        "sliced_wasserstein_before": was,
        "sliced_wasserstein_after": now,
        "sliced_wasserstein_improvement_pct": improvement(before=was, after=now),
    }


def metric_entry(before: MetricSet, after: MetricSet, index: int) -> MetricRecord:
    """One variable's row of `metrics.json`, in `MetricSet` field order."""
    entry: dict[str, float] = {}
    for name, was_all, now_all in zip(MetricSet._fields, before, after, strict=True):
        was: float = float(was_all[index])
        now: float = float(now_all[index])
        entry[f"{name}_before"] = was
        entry[f"{name}_after"] = now
        entry[f"{name}_improvement_pct"] = improvement(before=was, after=now)
    return cast(typ=MetricRecord, val=entry)


def improvement(before: float, after: float) -> float:
    return (1 - after / before) * 100 if before > 0 else 0.0
