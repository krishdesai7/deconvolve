"""Correctness checks for the HPC experiment on small samples."""

from __future__ import annotations

import json

import numpy as np
from deconvolve.coretypes import STANDARD_PRECISION
from deconvolve.evaluation.metrics import DeviceSamples

from benchmarks.paired_wasserstein import benchmark, benchmark_per_dim


def test_paired_distances_with_ties_and_unequal_samples() -> None:
    ref = np.array([[0, 2], [0, 2], [1, 2], [3, 2]], dtype=STANDARD_PRECISION)
    comp = np.array([[0, 2], [1, 2], [1, 2]], dtype=STANDARD_PRECISION)
    weights = np.array([0, 1, 4], dtype=STANDARD_PRECISION)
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
    ref = np.array([[0, 2], [0, 2], [1, 2], [3, 2]], dtype=STANDARD_PRECISION)
    comp = np.array([[0, 2], [1, 2], [3, 2]], dtype=STANDARD_PRECISION)
    weights = np.array([0, 1, 4], dtype=STANDARD_PRECISION)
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
