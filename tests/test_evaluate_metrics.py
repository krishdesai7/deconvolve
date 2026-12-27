"""The per-dimension metric kernels behind `metrics.json`.

Every one of them is now computed with `jnp` rather than scipy, so scipy is the
oracle these assert against rather than the implementation: `wasserstein_distance`
and `jensenshannon` are what the numbers in every run predating the port were
produced by, and a port that shifts them is a port that invalidates the archive.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import pytest
from deconvolve.coretypes import EXT_PREC, STD_PREC
from deconvolve.evaluation.metrics import (
    DeviceSamples,
    MetricSet,
    _bin_edges,
    _js_from_histograms,
    _normalized_histograms,
    _sliced_directions,
    _sliced_wasserstein,
    _triangular_from_histograms,
    improvement,
    joint_entry,
    js_per_dim,
    metric_entry,
    metrics_per_dim,
    paired_metrics_per_dim,
    triangular_per_dim,
    wd_per_dim,
)
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

from benchmarks.sliced import sliced_wasserstein as _reference_sliced

if TYPE_CHECKING:
    from deconvolve.coretypes import EventArray
    from numpy.typing import NDArray

_on_device = DeviceSamples.from_host


def _scipy_wd_per_dim(
    ref: np.ndarray, comp: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """`wd_per_dim`'s pre-port body, kept here as the oracle."""
    ref_2d: NDArray[np.double] = ref.reshape(-1, 1) if ref.ndim == 1 else ref
    comp_2d: NDArray[np.double] = comp.reshape(-1, 1) if comp.ndim == 1 else comp
    return np.array(
        object=[
            wasserstein_distance(ref_2d[:, i], comp_2d[:, i], v_weights=weights)
            for i in range(ref_2d.shape[1])
        ]
    )


def test_metric_entry_preserves_small_improvements_until_json() -> None:
    def scores(value: int) -> MetricSet[1]:  # ty: ignore[invalid-type-form]
        wd = np.array([value], dtype=STD_PREC)
        divergence = np.array([value], dtype=EXT_PREC)
        return MetricSet(wd, divergence, divergence)

    before = STD_PREC(10000)
    after = STD_PREC(9999)
    pct = improvement(before, after)
    assert isinstance(pct, EXT_PREC)
    assert pct == pytest.approx(0.01)
    record = metric_entry(scores(10000), scores(9999), index=0)
    assert all(type(value) is float for value in record.values())
    np.testing.assert_equal(record["wasserstein_improvement_pct"], float(pct))
    np.testing.assert_equal(record["jensenshannon_improvement_pct"], float(pct))
    np.testing.assert_equal(record["triangular_improvement_pct"], float(pct))


def test_zero_baseline_has_zero_improvement() -> None:
    pct = improvement(STD_PREC(0), STD_PREC(1))
    assert isinstance(pct, EXT_PREC)
    assert pct == 0


class TestNormalizedHistograms:
    def test_treats_1d_samples_as_one_feature(self) -> None:
        p, q = _normalized_histograms(
            _on_device(
                ref=np.array(object=[0.0, 0.0, 1.0, 1.0]),
                comp=np.array(object=[0.0, 1.0, 1.0, 1.0]),
            ),
            n_bins=2,
        )

        assert p.shape == (1, 2)
        assert q.shape == (1, 2)
        np.testing.assert_allclose(actual=p, desired=[[0.5, 0.5]])
        np.testing.assert_allclose(actual=q, desired=[[0.25, 0.75]])

    def test_rejects_mixed_rank_inputs(self) -> None:
        with pytest.raises(expected_exception=ValueError, match="same rank"):
            _ = _normalized_histograms(
                _on_device(
                    ref=np.array(object=[0.0, 1.0]),
                    comp=np.array(object=[[0.0, 1.0], [1.0, 0.0]]),
                ),
                n_bins=2,
            )

    def test_weights_only_comparison_samples(self) -> None:
        ref = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        comp = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])

        p, q = _normalized_histograms(
            _on_device(ref, comp, weights=np.array([1.0, 1.0, 2.0])), n_bins=2
        )

        np.testing.assert_allclose(p, [[0.5, 0.5], [0.5, 0.5]])
        np.testing.assert_allclose(q, [[0.25, 0.75], [0.5, 0.5]])

    def test_matches_numpy_binning_on_a_continuous_sample(self) -> None:
        """The bin a value lands in must agree with `np.histogram`'s edges.

        `jnp.searchsorted` against the same `linspace` is the whole of the port;
        an off-by-one at a bin boundary would move mass between neighbours and
        would not show up on the small hand-checked cases above.

        The reference is float64 on purpose. `np.histogram` accumulates in the
        weights' own dtype, so passing it float32 weights -- which is what the
        pre-port code did -- makes it the *less* accurate of the two, and
        asserting against it would pin this implementation to someone else's
        rounding. Tolerance is absolute rather than relative because an empty
        bin has no relative error and a near-empty one has an unbounded amount
        of it; absolute mass is what the divergences sum.
        """
        rng = np.random.default_rng(0)
        ref = rng.normal(size=(4000, 3)).astype(STD_PREC)
        comp = (rng.normal(size=(4000, 3)) * 1.4).astype(STD_PREC)
        weights = rng.gamma(2.0, size=4000).astype(STD_PREC)

        p, q = _normalized_histograms(_on_device(ref, comp, weights=weights), n_bins=64)
        edges = _bin_edges(jnp.asarray(ref), jnp.asarray(comp), 64)

        for i in range(3):
            h_ref = np.histogram(ref[:, i], bins=edges[i])[0].astype(np.float64)
            h_comp = np.histogram(
                comp[:, i], bins=edges[i], weights=weights.astype(np.float64)
            )[0]
            np.testing.assert_allclose(p[i], h_ref / h_ref.sum(), atol=1e-9)
            np.testing.assert_allclose(q[i], h_comp / h_comp.sum(), atol=1e-7)

    def test_leaves_an_empty_histogram_unnormalized(self) -> None:
        ref = np.array([[0.0], [1.0]], dtype=STD_PREC)
        comp = np.array([[0.0], [1.0]], dtype=STD_PREC)

        _, q = _normalized_histograms(
            _on_device(ref, comp, weights=np.zeros(2, dtype=STD_PREC)),
            n_bins=2,
        )

        np.testing.assert_allclose(q, [[0.0, 0.0]])


class TestBinEdges:
    def test_spans_each_column_s_combined_range(self) -> None:
        rng = np.random.default_rng(20)
        ref = rng.normal(size=(500, 3)).astype(STD_PREC)
        comp = (rng.normal(size=(500, 3)) * 2.0).astype(STD_PREC)

        edges = _bin_edges(jnp.asarray(ref), jnp.asarray(comp), 32)

        assert edges.shape == (3, 33)
        for i in range(3):
            lo = min(ref[:, i].min(), comp[:, i].min())
            hi = max(ref[:, i].max(), comp[:, i].max())
            np.testing.assert_array_equal(
                edges[i], np.linspace(lo, hi, 33, dtype=STD_PREC)
            )

    def test_edges_are_at_the_pin(self) -> None:
        """At a float32 pin, JAX would truncate float64 edges at the trace
        boundary, so the host and the device would bin against different
        numbers. Deciding the dtype here is what stops that.
        """
        rng = np.random.default_rng(21)
        ref = rng.normal(size=(100, 2)).astype(STD_PREC)
        comp = rng.normal(size=(100, 2)).astype(STD_PREC)

        assert _bin_edges(jnp.asarray(ref), jnp.asarray(comp), 8).dtype == STD_PREC


class TestDeviceSamples:
    def test_unweighted_reuses_the_uploaded_events(self) -> None:
        """Before and after share one upload; only the weights differ."""
        ref = np.zeros((3, 2), dtype=STD_PREC)
        comp = np.ones((4, 2), dtype=STD_PREC)
        after = _on_device(ref, comp, np.arange(4, dtype=STD_PREC))

        before = after.unweighted()

        assert before.ref is after.ref
        assert before.comp is after.comp
        np.testing.assert_array_equal(before.weights, np.ones(4))
        np.testing.assert_array_equal(after.weights, np.arange(4))


class TestWassersteinPerDim:
    def test_matches_scipy_on_weighted_columns(self) -> None:
        rng = np.random.default_rng(1)
        ref = rng.normal(size=(5000, 4)).astype(STD_PREC)
        comp = (rng.normal(size=(5000, 4)) * 1.3 + 0.2).astype(STD_PREC)
        weights = rng.gamma(2.0, size=5000).astype(STD_PREC)

        np.testing.assert_allclose(
            wd_per_dim(_on_device(ref=ref, comp=comp, weights=weights)),
            _scipy_wd_per_dim(ref, comp, weights),
            rtol=1e-5,
        )

    def test_matches_scipy_unweighted(self) -> None:
        rng = np.random.default_rng(2)
        ref = rng.normal(size=(5000, 4)).astype(STD_PREC)
        comp = (rng.normal(size=(5000, 4)) * 1.3 + 0.2).astype(STD_PREC)

        np.testing.assert_allclose(
            wd_per_dim(_on_device(ref=ref, comp=comp)),
            _scipy_wd_per_dim(ref, comp),
            rtol=1e-5,
        )

    def test_matches_scipy_when_the_two_samples_share_values(self) -> None:
        """Ties across the two samples are where a merged-CDF port goes wrong.

        Pooling and sorting puts equal values from `ref` and `comp` adjacent in
        an order the sort picks; the distance is only invariant to that choice
        because the gaps it multiplies are zero. Integers force the case.
        """
        rng = np.random.default_rng(3)
        ref = rng.integers(0, 8, size=(3000, 2)).astype(STD_PREC)
        comp = rng.integers(0, 8, size=(3000, 2)).astype(STD_PREC)
        weights = rng.gamma(2.0, size=3000).astype(STD_PREC)

        np.testing.assert_allclose(
            wd_per_dim(_on_device(ref=ref, comp=comp, weights=weights)),
            _scipy_wd_per_dim(ref, comp, weights),
            rtol=1e-5,
        )

    def test_is_invariant_to_rescaling_the_weights(self) -> None:
        rng = np.random.default_rng(4)
        ref = rng.normal(size=(2000, 2)).astype(STD_PREC)
        comp = rng.normal(size=(2000, 2)).astype(STD_PREC)
        weights = rng.gamma(2.0, size=2000).astype(STD_PREC)

        np.testing.assert_allclose(
            wd_per_dim(_on_device(ref=ref, comp=comp, weights=weights)),
            wd_per_dim(_on_device(ref=ref, comp=comp, weights=weights * 7.5)),
            rtol=1e-5,
        )

    def test_handles_a_flat_1d_sample(self) -> None:
        rng = np.random.default_rng(5)
        ref = rng.normal(size=2000).astype(STD_PREC)
        comp = (rng.normal(size=2000) + 0.5).astype(STD_PREC)

        result = wd_per_dim(_on_device(ref=ref, comp=comp))

        assert result.shape == (1,)
        np.testing.assert_allclose(result, _scipy_wd_per_dim(ref, comp), rtol=1e-5)


class TestDivergencesPerDim:
    def test_js_reduces_over_histogram_bins(self) -> None:
        ref = np.array([[0.0, 0.0], [0.0, 1.0]])
        comp = np.array([[1.0, 0.0], [1.0, 1.0]])

        result = js_per_dim(_on_device(ref, comp), n_bins=2)

        np.testing.assert_allclose(result, [np.log(2.0), 0.0], atol=1e-15)

    def test_triangular_reduces_over_histogram_bins(self) -> None:
        ref = np.array([[0.0, 0.0], [0.0, 1.0]])
        comp = np.array([[1.0, 0.0], [1.0, 1.0]])

        result = triangular_per_dim(_on_device(ref, comp), n_bins=2)

        np.testing.assert_allclose(result, [2.0, 0.0], atol=1e-15)

    def test_js_of_an_empty_histogram_is_not_a_number(self) -> None:
        """A histogram with no mass has no distribution to be a divergence from.

        `scipy.spatial.distance.jensenshannon` divides each input by its own
        sum, so an all-zero row comes back NaN rather than 0 --- and 0 would be
        the actively wrong answer, since it reads as "these agree perfectly".
        `_normalized_histograms` leaves such a row unnormalized, so preserving
        the NaN is the reimplementation's job rather than something it inherits.
        """
        p = np.array([[0.5, 0.5]])
        q = np.array([[0.0, 0.0]])

        assert np.isnan(_js_from_histograms(p, q)).all()

    def test_js_matches_scipy_on_a_continuous_sample(self) -> None:
        """Our JS and scipy's must agree on *one* pair of histograms.

        The histograms are built once and handed to both sides rather than
        rebuilt for each. `_counts` scatters into its bins with `.at[].add`,
        which on a GPU is an atomic scatter-add: the summation order varies
        between two invocations of the same kernel on the same input, so a
        second call returns counts differing in the last float32 ulp. Calling
        `js_per_dim` here for the actual and `_normalized_histograms` for the
        expected therefore compared two slightly different distributions and
        failed at 4e-8 relative on GPU while passing on CPU, where the scatter
        is sequential. What is being asserted is the divergence, not the
        determinism of the binning; `js_per_dim`'s own wiring is covered by
        `test_js_reduces_over_histogram_bins`.
        """
        rng = np.random.default_rng(6)
        ref = rng.normal(size=(4000, 3)).astype(STD_PREC)
        comp = (rng.normal(size=(4000, 3)) * 1.4).astype(STD_PREC)
        weights = rng.gamma(2.0, size=4000).astype(STD_PREC)

        p, q = _normalized_histograms(
            _on_device(ref, comp, weights=weights), n_bins=100
        )
        expected = np.array([jensenshannon(p[i], q[i]) ** 2 for i in range(3)])

        np.testing.assert_allclose(_js_from_histograms(p, q), expected, rtol=1e-9)


class TestFloat32Histograms:
    """What the device float32 scatter costs, measured against float64.

    This is the one place the port could have moved a published number, so it
    is pinned rather than argued about. It is pinned against float64 and not
    against the code being replaced: `np.histogram` sums weights in the dtype
    it is handed, so the pre-port path was itself float32 and is the weaker of
    the two references.
    """

    @staticmethod
    def _float64_histograms(
        ref: np.ndarray, comp: np.ndarray, weights: np.ndarray, n_bins: int
    ) -> tuple[np.ndarray, np.ndarray]:
        p = np.empty((ref.shape[1], n_bins))
        q = np.empty((ref.shape[1], n_bins))
        edges = _bin_edges(jnp.asarray(ref), jnp.asarray(comp), n_bins)
        for i in range(ref.shape[1]):
            h_ref: NDArray[np.float64] = np.histogram(ref[:, i], bins=edges[i])[
                0
            ].astype(np.float64)
            h_comp: NDArray[np.float64] = np.histogram(
                comp[:, i], bins=edges[i], weights=weights.astype(np.float64)
            )[0]
            p[i] = h_ref / h_ref.sum()
            q[i] = h_comp / h_comp.sum()
        return p, q

    def test_the_divergences_land_within_a_printed_digit_of_float64(self) -> None:
        """JS is displayed at six decimals, the triangular discriminator at four.

        The two bounds are stated differently because the metrics are: JS is a
        probability-scale number bounded by log 2, so an absolute bound says
        what reaches its printed digit, while the triangular discriminator is
        displayed x1e3 and runs to ~100 there, where the same statement has to
        be relative. Both come to the same place -- a few times 1e-7 of the
        value, two digits below anything printed.

        **The JS bound is 1e-7 and not the 9e-9 the gap actually measures,
        because the gap is platform-dependent.** `_counts` accumulates the
        scatter in float32, and the order it accumulates in is the hardware's
        choice: on a CPU the float32-to-float64 gap here is ~9e-9, on an A100
        it is ~1.3e-8. This assertion was originally `atol=1e-8`, which against
        `assert_allclose`'s default `rtol=1e-7` came to an effective 1.26e-8 --
        and the A100 returned 1.288e-8, failing by two percent. Pinning a
        measured constant was the error; what the test is for is the claim in
        its own name, that float32 binning does not disturb the digit
        `metrics.json` prints. JS prints at six decimals, so 1e-7 is a tenth of
        the last printed digit, eight times the largest gap either platform has
        shown, and still well inside the 5.9e-7 of the `np.histogram` path this
        replaced -- so a regression to that would still fail here.
        """
        rng = np.random.default_rng(11)
        ref = rng.normal(size=(20000, 3)).astype(STD_PREC)
        comp = (rng.normal(size=(20000, 3)) * 1.4).astype(STD_PREC)
        weights = rng.gamma(2.0, size=20000).astype(STD_PREC)

        p, q = _normalized_histograms(
            _on_device(ref, comp, weights=weights), n_bins=100
        )
        exact_p, exact_q = self._float64_histograms(ref, comp, weights, 100)

        np.testing.assert_allclose(
            _js_from_histograms(p, q),
            _js_from_histograms(exact_p, exact_q),
            atol=1e-7,
        )
        np.testing.assert_allclose(
            _triangular_from_histograms(p, q),
            _triangular_from_histograms(exact_p, exact_q),
            rtol=1e-6,
            atol=1e-12,
        )

    @pytest.mark.skipif(
        np.finfo(STD_PREC).bits > 32,
        reason="at a float64 pin neither path rounds enough to compare",
    )
    def test_beats_the_float32_numpy_path_it_replaced(self) -> None:
        """Centering the weights before the scatter is what buys this.

        Scattering them raw would sum ~200 magnitudes per bin, which is what
        `np.histogram` does with float32 weights. Both are float32 reductions;
        only one of them sums residuals.
        """
        rng = np.random.default_rng(12)
        ref = rng.normal(size=(20000, 3)).astype(STD_PREC)
        comp = (rng.normal(size=(20000, 3)) * 1.4).astype(STD_PREC)
        weights = rng.gamma(2.0, size=20000).astype(STD_PREC)

        _, q = _normalized_histograms(
            _on_device(ref, comp, weights=weights), n_bins=100
        )
        _, exact_q = self._float64_histograms(ref, comp, weights, 100)

        legacy_q = np.empty_like(exact_q)
        edges = _bin_edges(jnp.asarray(ref), jnp.asarray(comp), 100)
        for i in range(3):
            h = np.histogram(comp[:, i], bins=edges[i], weights=weights)[0].astype(
                np.float64
            )
            legacy_q[i] = h / h.sum()

        assert np.abs(q - exact_q).max() < np.abs(legacy_q - exact_q).max()


class TestFusedMetrics:
    """`metrics_per_dim` scores one weighting for independent queries.

    It shares one histogram between the two divergences instead of building it
    twice, so what has to hold is that sharing changed no number.

    Unlike `test_js_matches_scipy_on_a_continuous_sample`, these cannot build
    the histogram once and hand it to both sides: that the fused and unfused
    paths each bin the sample for themselves **is** the claim. So the two
    divergences are compared at `rtol=1e-6` rather than `assert_allclose`'s
    default `1e-7`. `_counts` scatters with `.at[].add`, which on a GPU is an
    atomic accumulation whose summation order varies between calls, and the
    resulting last-ulp disagreement is worth ~4e-8 relative on a divergence
    and has been measured at 1.05e-7 --- i.e. straddling the default, which
    made these two a coin flip on the cluster and a certainty on a CPU. 1e-6
    clears the noise and stays three orders inside anything a real fusion bug
    could produce, since sharing a histogram either changes the algebra
    outright or changes nothing.

    Wasserstein stays at the default. Its scan is an ordered reduction with no
    atomics, so the agreement there is exact and worth continuing to pin.
    """

    def test_agrees_with_the_individual_helpers(self) -> None:
        rng = np.random.default_rng(7)
        ref = rng.normal(size=(4000, 3)).astype(STD_PREC)
        comp = (rng.normal(size=(4000, 3)) * 1.4 + 0.1).astype(STD_PREC)

        fused = metrics_per_dim(_on_device(ref, comp))

        np.testing.assert_allclose(
            fused.wasserstein, wd_per_dim(_on_device(ref=ref, comp=comp))
        )
        np.testing.assert_allclose(
            fused.jensenshannon, js_per_dim(_on_device(ref, comp)), rtol=1e-6
        )
        np.testing.assert_allclose(
            fused.triangular, triangular_per_dim(_on_device(ref, comp)), rtol=1e-6
        )

    def test_agrees_with_the_individual_helpers_when_weighted(self) -> None:
        rng = np.random.default_rng(8)
        ref = rng.normal(size=(4000, 3)).astype(STD_PREC)
        comp = (rng.normal(size=(4000, 3)) * 1.4 + 0.1).astype(STD_PREC)
        w = rng.gamma(2.0, size=4000).astype(STD_PREC)

        fused = metrics_per_dim(_on_device(ref, comp, weights=w))

        np.testing.assert_allclose(
            fused.wasserstein, wd_per_dim(_on_device(ref=ref, comp=comp, weights=w))
        )
        np.testing.assert_allclose(
            fused.jensenshannon,
            js_per_dim(_on_device(ref, comp, weights=w)),
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            fused.triangular,
            triangular_per_dim(_on_device(ref, comp, weights=w)),
            rtol=1e-6,
        )


def test_paired_metrics_against_independent_two_bin_scores() -> None:
    # Both the interior edge and the maximum belong to the second bin.
    ref = np.array([[0, 0], [1, 0], [2, 0], [2, 2]], dtype=STD_PREC)
    comp = np.array([[0, 2], [1, 0], [2, 1]], dtype=STD_PREC)
    weights = np.array([0, 2, 1], dtype=STD_PREC)
    before, after = paired_metrics_per_dim(_on_device(ref, comp, weights), n_bins=2)
    p = np.array([[1, 3], [3, 1]], dtype=np.double) / 4
    for result, mass, expected in (
        (before, None, [[1, 2], [1, 2]]),
        (after, weights, [[0, 3], [2, 1]]),
    ):
        q = np.asarray(expected, dtype=np.double) / 3
        np.testing.assert_allclose(
            result.wasserstein, _scipy_wd_per_dim(ref, comp, mass), atol=1e-6
        )
        np.testing.assert_allclose(
            result.jensenshannon,
            np.array([jensenshannon(p[i], q[i]) ** 2 for i in range(2)]),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            result.triangular, np.sum((p - q) ** 2 / (p + q), axis=1), atol=1e-12
        )


class TestSlicedWasserstein:
    """The one joint number in `metrics.json`.

    `benchmarks/sliced.py` is the float64 host reference this device port is
    held against; it draws the same directions from the same seed, so the two
    must agree to float32 accuracy, not merely in distribution.
    """

    def _samples(
        self, seed: int, n: int = 6000
    ) -> tuple[EventArray, EventArray, EventArray]:
        rng = np.random.default_rng(seed)
        # Wildly different scales per axis: what the standardization is for.
        scales = np.array([1.0, 10.0, 100.0, 0.1])
        ref: EventArray = (rng.normal(size=(n, 4)) * scales).astype(STD_PREC)
        comp: EventArray = ((rng.normal(size=(n, 4)) * 1.3 + 0.2) * scales).astype(
            STD_PREC
        )
        w = rng.gamma(2.0, size=n).astype(STD_PREC)
        return ref, comp, w

    def test_draws_the_benchmarks_directions(self) -> None:
        from benchmarks.sliced import _directions

        np.testing.assert_allclose(
            _sliced_directions(5, n_projections=64, seed=3),  # ty: ignore[invalid-argument-type]
            _directions(3, 5, 64).T,
            rtol=1e-6,
        )

    def test_matches_the_float64_reference_unweighted(self) -> None:
        ref, comp, _ = self._samples(0)
        assert _sliced_wasserstein(_on_device(ref, comp)) == pytest.approx(
            _reference_sliced(ref, comp, seed=0), rel=1e-5
        )

    def test_matches_the_float64_reference_weighted(self) -> None:
        ref, comp, w = self._samples(1)
        assert _sliced_wasserstein(_on_device(ref, comp, w)) == pytest.approx(
            _reference_sliced(ref, comp, seed=0, comp_weights=w), rel=1e-5
        )

    def test_is_invariant_to_rescaling_the_weights(self) -> None:
        ref, comp, w = self._samples(2)
        assert _sliced_wasserstein(_on_device(ref, comp, w * 37.0)) == pytest.approx(
            _sliced_wasserstein(_on_device(ref, comp, w)), rel=1e-5
        )

    def test_is_invariant_to_rescaling_an_observable(self) -> None:
        """Standardized against the reference, so units cannot pick the winner."""
        ref, comp, _ = self._samples(3)
        stretch = np.array([1.0, 1e3, 1.0, 1.0], dtype=STD_PREC)
        assert _sliced_wasserstein(
            _on_device(ref * stretch, comp * stretch)
        ) == pytest.approx(_sliced_wasserstein(_on_device(ref, comp)), rel=1e-4)

    def test_sees_correlation_that_the_axis_metrics_miss(self) -> None:
        """Identical marginals, opposite correlation: the reason it exists."""
        rng = np.random.default_rng(4)
        n = 20_000
        cov_pos = np.array([[1.0, 0.8], [0.8, 1.0]])
        cov_neg = np.array([[1.0, -0.8], [-0.8, 1.0]])
        a = rng.multivariate_normal([0, 0], cov_pos, size=n).astype(STD_PREC)
        b = rng.multivariate_normal([0, 0], cov_neg, size=n).astype(STD_PREC)
        same = rng.multivariate_normal([0, 0], cov_pos, size=n).astype(STD_PREC)

        per_axis_gap = wd_per_dim(_on_device(a, b)).max()
        per_axis_floor = wd_per_dim(_on_device(a, same)).max()
        assert per_axis_gap < 3 * per_axis_floor

        assert _sliced_wasserstein(_on_device(a, b)) > 10 * _sliced_wasserstein(
            _on_device(a, same)
        )

    def test_a_projection_count_off_the_block_size_still_averages_them_all(
        self,
    ) -> None:
        ref, comp, _ = self._samples(5, n=2000)
        assert _sliced_wasserstein(
            _on_device(ref, comp), n_projections=40
        ) == pytest.approx(
            _reference_sliced(ref, comp, seed=0, n_projections=40), rel=1e-5
        )

    def test_joint_entry_scores_before_and_after(self) -> None:
        ref, comp, w = self._samples(6)

        entry = joint_entry(_on_device(ref, comp, w))

        before = _sliced_wasserstein(_on_device(ref, comp))
        assert isinstance(before, STD_PREC)
        assert all(type(value) is float for value in entry.values())
        assert entry["sliced_wasserstein_before"] == pytest.approx(before)
        assert entry["sliced_wasserstein_after"] == pytest.approx(
            _sliced_wasserstein(_on_device(ref, comp, w))
        )
        assert entry["sliced_wasserstein_before"] == pytest.approx(
            _reference_sliced(ref, comp, seed=0), rel=1e-5
        )
        assert entry["sliced_wasserstein_after"] == pytest.approx(
            _reference_sliced(ref, comp, seed=0, comp_weights=w), rel=1e-5
        )
        assert entry["sliced_wasserstein_improvement_pct"] == pytest.approx(
            (1 - entry["sliced_wasserstein_after"] / entry["sliced_wasserstein_before"])
            * 100
        )
