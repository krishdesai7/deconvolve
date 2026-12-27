"""Correctness checks for the HPC experiment on small samples."""

from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np
from deconvolve.coretypes import STD_PREC
from deconvolve.evaluation.metrics import DeviceSamples

from benchmarks.paired_wasserstein import benchmark, benchmark_per_dim


def test_paired_distances_with_ties_and_unequal_samples() -> None:
    ref = np.array([[0, 2], [0, 2], [1, 2], [3, 2]], dtype=STD_PREC)
    comp = np.array([[0, 2], [1, 2], [1, 2]], dtype=STD_PREC)
    weights = np.array([0, 1, 4], dtype=STD_PREC)
    samples = DeviceSamples.from_host(ref, comp, weights)
    report = benchmark(samples, repeats=2, warmups=1)
    assert report["passed"]
    _ = json.dumps(report, allow_nan=False)
    assert len(report["existing_ms"]) == len(report["paired_ms"]) == 2
    assert (
        report["paired"]["sliced_wasserstein_before"]
        != report["paired"]["sliced_wasserstein_after"]
    )


def test_per_dim_benchmark_checks_both_weightings_on_every_axis() -> None:
    # Include repeated endpoints, unequal population sizes and a constant axis.
    ref = np.array([[0, 2], [0, 2], [1, 2], [3, 2]], dtype=STD_PREC)
    comp = np.array([[0, 2], [1, 2], [3, 2]], dtype=STD_PREC)
    weights = np.array([0, 1, 4], dtype=STD_PREC)
    samples = DeviceSamples.from_host(ref, comp, weights)
    report = benchmark_per_dim(samples, repeats=2, warmups=1)
    assert report["passed"]
    _ = json.dumps(report, allow_nan=False)
    assert len(report["existing_ms"]) == len(report["paired_ms"]) == 2
    agreement = report["agreement"]
    for metric in ("wasserstein", "jensenshannon", "triangular"):
        before = agreement[f"{metric}_before"]
        after = agreement[f"{metric}_after"]
        assert before["existing"][0] != after["existing"][0]
        for row in (before, after):
            assert row["mismatches"] == 0
            assert len(row["max_abs_by_axis"]) == 2
            assert row["paired"][1] == 0


def test_per_dim_benchmark_uses_independent_ibu_weights() -> None:
    # The columns are identical. Only the second marginal is reweighted.
    ref = np.array([[0, 0], [1, 1], [2, 2]], dtype=STD_PREC)
    comp = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=STD_PREC)
    weights = jnp.array([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=STD_PREC)
    samples = DeviceSamples.from_host(ref, comp)
    report = benchmark_per_dim(samples, repeats=1, warmups=1, marginal_weights=weights)
    assert report["passed"]
    agreement = report["agreement"]
    np.testing.assert_allclose(
        agreement["wasserstein_before"]["paired"], [0.5, 0.5], atol=1e-6
    )
    np.testing.assert_allclose(
        agreement["wasserstein_after"]["paired"], [0.5, 0], atol=1e-6
    )
