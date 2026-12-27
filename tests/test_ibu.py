from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from deconvolve.baselines import _shared as shared
from deconvolve.baselines import ibu
from deconvolve.coretypes import (
    DEFAULT_PURITY_THRESHOLD,
    STD_PREC,
    ZXY,
    DatasetSplits,
    Events,
    Populations,
    RunConfig,
    artifacts_dir,
    convert_config,
)
from deconvolve.data import ArrayDataset, DeconvolveDataset
from deconvolve.evaluation import DeviceSamples, evaluate, joint_entry
from deconvolve.evaluation.metrics import metric_entry, metrics_per_dim
from deconvolve.instrumentation import timing
from deconvolve.training.models import build_generator

from tests._run_config import run_config_dict

if TYPE_CHECKING:
    from collections.abc import Callable

    from deconvolve.baselines import VariableUnfolding
    from deconvolve.coretypes import EventArray
    from numpy.typing import NDArray


def _split(z: list[list[float]], x: list[list[float]], y: list[int]) -> ArrayDataset:
    return ArrayDataset(
        ZXY(
            Events(
                np.asarray(z, dtype=STD_PREC),
                np.asarray(x, dtype=STD_PREC),
            ),
            np.asarray(y, dtype=np.ubyte),
        ),
        batch_size=8,
    )


def _splits() -> DatasetSplits:
    return DatasetSplits(
        train=_split(
            [[0.2], [0.4], [1.2], [1.4]],
            [[-1.0], [0.5], [1.1], [3.0]],
            [0, 1, 0, 1],
        ),
        val=_split([[0.6], [1.6]], [[0.7], [1.7]], [0, 1]),
        test=_split(
            [[0.8], [1.8], [0.9], [1.9]],
            [[0.9], [2.5], [0.8], [2.2]],
            [0, 0, 1, 1],
        ),
    )


def _config(**overrides: Any) -> RunConfig:
    return convert_config(run_config_dict(**overrides), target=RunConfig)


def test_assign_bins_saturates_underflow_and_overflow() -> None:
    edges = np.array([0.0, 1.0, 2.0], dtype=STD_PREC)
    values = np.array([-3.0, 0.0, 0.4, 1.0, 2.0, 8.0], dtype=STD_PREC)

    indices = ibu._assign_bins(values, edges)

    np.testing.assert_array_equal(indices, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(ibu._bin_counts(indices, 2), [3.0, 3.0])


@pytest.mark.parametrize("n_bins", [1, 6, 17, 18, 50])
def test_bin_indices_match_saturated_digitize(n_bins: int) -> None:
    edges = np.linspace(-2, 2, n_bins + 1, dtype=STD_PREC)
    values = np.concatenate((edges - 1, edges, edges + 1))[::-1]
    expected = np.clip(np.digitize(values, edges), 1, n_bins) - 1
    np.testing.assert_array_equal(
        ibu._assign_bins(values, edges), expected, strict=True
    )


def test_response_counts_repeated_pairs_and_keeps_empty_rows() -> None:
    truth = np.array([0, 0, 0, 2], dtype=np.intp)
    reco = np.array([1, 1, 2, 0], dtype=np.intp)
    expected = np.array([[0, 2 / 3, 1 / 3], [0, 0, 0], [1, 0, 0]], dtype=STD_PREC)
    np.testing.assert_array_equal(
        ibu._build_response(truth, reco, 3), expected, strict=True
    )


def _direct_purity_edge(
    gen: EventArray, sim: EventArray, lo: STD_PREC, cutoff: STD_PREC
) -> STD_PREC | None:
    for hi in np.linspace(lo + 1 / 100, gen.max(), 100, dtype=STD_PREC):
        truth = (lo <= gen) & (gen < hi)
        total = np.count_nonzero(truth)
        if not total:
            continue
        both = truth & (lo <= sim) & (sim < hi)
        if STD_PREC(np.count_nonzero(both) / total) > cutoff:
            return STD_PREC(hi)
    return None


@pytest.mark.parametrize("threshold", [0.0, 0.5, 2 / 3, 1.0])
def test_purity_edges_match_direct_paired_counts(threshold: float) -> None:
    # Ties and migrations across both boundaries exercise the half-open intervals.
    gen = np.array([0, 0, 0, 1, 1, 2, 2, 3, 4], dtype=STD_PREC)
    sim = np.array([0, 0, 1, 0, 1, 2, 3, 2, 4], dtype=STD_PREC)
    cutoff = STD_PREC(threshold)

    expected = [gen.min()]
    while expected[-1] < gen.max():
        edge = _direct_purity_edge(gen, sim, expected[-1], cutoff)
        if edge is None:
            break
        expected.append(edge)
    np.testing.assert_array_equal(
        ibu._purity_bins(gen, sim, cutoff), np.asarray(expected), strict=True
    )


def test_saturating_counts_conserve_observed_population() -> None:
    edges = np.array([0.0, 1.0, 2.0], dtype=STD_PREC)
    observed = np.array([-2.0, 0.5, 4.0], dtype=STD_PREC)

    counts = ibu._bin_counts(ibu._assign_bins(observed, edges), 2)

    assert counts.sum() == observed.size
    np.testing.assert_array_equal(counts, [2.0, 1.0])


def test_load_populations_names_response_and_test_populations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shared, "load_splits", lambda *_a, **_k: _splits())
    fit, test = shared.load_populations(_config(dim=1), Path())

    # Train (2 MC + 2 nature) plus val (1 + 1) --- the test split's 2 + 2 are
    # excluded, which is the whole point of the field being called `fit`.
    assert fit.mc.z.shape == (3, 1)
    assert fit.mc.x.shape == (3, 1)
    assert fit.data.shape == (3, 1)
    assert test.mc.z.shape == (2, 1)
    assert test.data.shape == (2, 1)


def test_the_fit_population_contains_no_test_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The claim the metrics rest on, checked by value rather than by count.

    Fitting on every split and scoring a subset of it is the convention in the
    unfolding literature; it is also how this code behaved until the populations
    were split in two, so it is worth a test that fails loudly if `Split.ALL`
    ever comes back.
    """
    splits = _splits()
    monkeypatch.setattr(shared, "load_splits", lambda *_a, **_k: splits)
    fit, test = shared.load_populations(_config(dim=1), Path())

    def z_values(pops: Populations) -> set[float]:
        both = np.concatenate([pops.mc.z.ravel(), pops.data.ravel()])
        return {float(v) for v in both}

    fitted, held_out = z_values(fit), z_values(test)

    assert fitted.isdisjoint(held_out)
    # And accounts for every row: fit is exactly train+val, test exactly test.
    assert len(fit.mc) + len(fit.data) == splits.train.size + splits.val.size
    assert len(test.mc) + len(test.data) == splits.test.size


def test_unfolded_to_bin_weights_uses_explicit_zero_prior_semantics() -> None:
    weights = ibu._unfolded_to_bin_weights(
        np.array([4.0, 0.0], dtype=STD_PREC),
        np.array([2.0, 0.0], dtype=STD_PREC),
    )

    np.testing.assert_array_equal(weights, [2.0, 0.0])


def test_unfolded_to_bin_weights_rejects_mass_without_prior() -> None:
    with pytest.raises(ValueError, match="zero-prior"):
        _ = ibu._unfolded_to_bin_weights(
            np.array([4.0, 1.0], dtype=STD_PREC),
            np.array([2.0, 0.0], dtype=STD_PREC),
        )


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        (np.array([0.0, 0.0]), "strictly positive"),
        (np.array([-1.0, 2.0]), "nonnegative"),
        (np.array([1.0, np.inf]), "finite"),
        (np.array([1.0, np.nan]), "finite"),
    ],
)
def test_normalize_weights_rejects_invalid_vectors(
    weights: EventArray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = ibu._normalize_weights(weights)


def test_normalize_weights_returns_mean_one() -> None:
    normalized = ibu._normalize_weights(np.array([1.0, 2.0, 3.0], dtype=STD_PREC))

    assert normalized.mean() == pytest.approx(1.0)
    assert np.all(normalized >= 0)


def test_unfold_variable_reports_insufficient_bins_as_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ibu,
        "_purity_bins",
        lambda *_args, **_kwargs: np.array([0.0, 1.0], dtype=STD_PREC),
    )

    result = ibu.unfold_variable(
        variable_name="dim_0",
        mc_gen=np.array([0.2, 0.8], dtype=STD_PREC),
        mc_sim=np.array([0.3, 0.7], dtype=STD_PREC),
        observed=np.array([-1.0, 2.0], dtype=STD_PREC),
        n_iterations=2,
        purity_threshold=DEFAULT_PURITY_THRESHOLD,
    )

    assert result.outcome.status == "skipped"
    assert result.outcome.skip_reason == "fewer than two purity bins"
    assert result.reweighting is None
    np.testing.assert_array_equal(
        result.weights_for(np.array([0.4, 0.6], dtype=STD_PREC)),
        np.ones(shape=2, dtype=STD_PREC),
        strict=True,
    )


def test_unfold_variable_returns_safe_mean_one_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ibu,
        "_purity_bins",
        lambda *_args, **_kwargs: np.array([0.0, 1.0, 2.0], dtype=STD_PREC),
    )

    result = ibu.unfold_variable(
        variable_name="dim_0",
        mc_gen=np.array([0.2, 0.8, 1.2, 1.8], dtype=STD_PREC),
        mc_sim=np.array([-1.0, 0.7, 1.3, 3.0], dtype=STD_PREC),
        observed=np.array([-2.0, 0.4, 1.4, 4.0], dtype=STD_PREC),
        n_iterations=2,
        purity_threshold=DEFAULT_PURITY_THRESHOLD,
    )
    weights: EventArray = result.weights_for(
        gen=np.array(object=[0.2, 1.8], dtype=STD_PREC)
    )

    assert result.outcome.status == "completed"
    assert result.outcome.n_bins == 2
    assert np.all(a=np.isfinite(weights))
    assert np.all(a=weights >= 0)
    assert weights.mean() == pytest.approx(expected=1.0)


def test_unfolds_in_single_precision_end_to_end() -> None:
    """IBU runs at float32 to match the precision its published results use.

    Real purity binning on a realistic number of events, so the population
    count checks and the mean-one postcondition are exercised against float32
    arithmetic rather than assumed to survive it.
    """
    rng: np.random.Generator = np.random.default_rng(seed=0)
    n = 20_000
    mc_gen: EventArray = rng.normal(size=n).astype(dtype=STD_PREC)
    mc_sim: EventArray = (
        mc_gen + 0.3 * rng.normal(size=n).astype(dtype=STD_PREC)
    ).astype(STD_PREC)
    observed: EventArray = (0.5 + rng.normal(size=n).astype(dtype=STD_PREC)).astype(
        dtype=STD_PREC
    )

    result: VariableUnfolding = ibu.unfold_variable(
        variable_name="dim_0",
        mc_gen=mc_gen,
        mc_sim=mc_sim,
        observed=observed,
        n_iterations=4,
        purity_threshold=STD_PREC(0.5),
    )

    assert result.outcome.status == "completed"
    assert result.reweighting is not None
    assert result.reweighting.bin_weights.dtype == STD_PREC
    assert result.reweighting.edges.dtype == STD_PREC

    weights = result.weights_for(mc_gen)
    assert weights.dtype == STD_PREC
    assert weights.mean(dtype=STD_PREC) == pytest.approx(1.0, rel=1e-5)


def test_unfolding_applies_to_a_sample_it_was_not_fit_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The learned object is per-bin, so the sample it scores is a free choice."""
    monkeypatch.setattr(
        ibu,
        "_purity_bins",
        lambda *_args, **_kwargs: np.array([0.0, 1.0, 2.0], dtype=STD_PREC),
    )

    result = ibu.unfold_variable(
        variable_name="dim_0",
        mc_gen=np.array([0.2, 0.8, 1.2, 1.8], dtype=STD_PREC),
        mc_sim=np.array([-1.0, 0.7, 1.3, 3.0], dtype=STD_PREC),
        observed=np.array([-2.0, 0.4, 1.4, 4.0], dtype=STD_PREC),
        n_iterations=2,
        purity_threshold=DEFAULT_PURITY_THRESHOLD,
    )

    assert result.reweighting is not None
    assert result.reweighting.bin_weights.size == 2
    # Any number of events, in any order, so long as they are the same variable.
    for size in (2, 7, 50):
        gen = np.linspace(0.0, 2.0, size, dtype=STD_PREC)
        assert result.weights_for(gen).shape == (size,)


@pytest.mark.parametrize(
    ("corrupt_call", "population"),
    [(1, "MC"), (2, "Data")],
)
def test_unfold_variable_reports_population_count_mismatch(
    monkeypatch: pytest.MonkeyPatch, corrupt_call: int, population: str
) -> None:
    monkeypatch.setattr(
        ibu,
        "_purity_bins",
        lambda *_args, **_kwargs: np.array([0.0, 1.0, 2.0], dtype=STD_PREC),
    )
    real_bin_counts: Callable[[NDArray[np.intp], int], NDArray[np.intp]] = (
        ibu._bin_counts
    )
    call_count = 0

    def dropping_bin_counts(indices: NDArray[np.intp], n_bins: int) -> NDArray[np.intp]:
        nonlocal call_count
        call_count += 1
        counts = real_bin_counts(indices, n_bins)
        if call_count == corrupt_call:
            # numpy stubs type a scalar element access as Any
            counts[-1] -= 1
        return counts

    monkeypatch.setattr(ibu, "_bin_counts", dropping_bin_counts)

    with pytest.raises(ValueError, match=rf"{population}.*3.*4"):
        _ = ibu.unfold_variable(
            variable_name="dim_0",
            mc_gen=np.array([0.2, 0.8, 1.2, 1.8], dtype=STD_PREC),
            mc_sim=np.array([0.3, 0.7, 1.3, 1.7], dtype=STD_PREC),
            observed=np.array([0.1, 0.9, 1.1, 1.9], dtype=STD_PREC),
            n_iterations=2,
            purity_threshold=DEFAULT_PURITY_THRESHOLD,
        )


def test_ibu_marginals_match_independent_scores_and_joint_uses_product() -> None:
    z = np.array([[0, 2], [1, 4], [3, 5], [4, 7]], dtype=STD_PREC)
    x = z + STD_PREC(0.5)
    test = Populations(mc=Events(z, x), data=z[:3], truth=x[1:])
    # Different row sums exercise per-variable normalization.
    weights = np.array([[1, 2, 4, 1], [3, 1, 1, 1]], dtype=STD_PREC)
    joint = ibu.joint_weights(weights)
    names = ("a", "b")
    scores = evaluate.score_populations(test, joint, names, marginal_weights=weights)
    assert list(scores) == [
        "detector_a",
        "detector_b",
        "particle_a",
        "particle_b",
        "joint",
    ]
    for level, ref, comp in (("detector", test.data, x), ("particle", test.truth, z)):
        expected_joint = joint_entry(DeviceSamples.from_host(ref, comp, joint))
        assert scores["joint"][level] == pytest.approx(expected_joint)
        for i, name in enumerate(names):
            samples = DeviceSamples.from_host(ref[:, i], comp[:, i], weights[i])
            expected = metric_entry(
                metrics_per_dim(samples.unweighted()), metrics_per_dim(samples), index=0
            )
            assert scores[f"{level}_{name}"] == pytest.approx(expected, abs=1e-5)


def test_transposed_marginal_weights_are_rejected() -> None:
    test = _splits().test.as_arrays().partition()
    weights = np.ones(len(test.mc), dtype=STD_PREC)
    with pytest.raises(ValueError, match="marginal_weights shape"):
        _ = evaluate.score_populations(
            test, weights, ("a",), marginal_weights=weights[:, None]
        )


def test_fit_ibu_returns_named_aligned_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shared, "load_splits", lambda *_a, **_k: _splits())
    monkeypatch.setattr(
        ibu,
        "_purity_bins",
        lambda *_args, **_kwargs: np.array([0.0, 1.0], dtype=STD_PREC),
    )
    config = _config(dim=1)

    result = ibu.fit_ibu(
        shared.load_populations(config, Path()),
        config.variable_names,
        purity_threshold=DEFAULT_PURITY_THRESHOLD,
        n_iterations=2,
    )

    assert isinstance(result, ibu.IBUResult)
    assert result.variable_names == ("dim_0",)
    assert result.weights.shape == (1, 2)
    # Cast at IBU's boundary: the splits above are the float64 Deconvolve trains on.
    assert result.weights.dtype == STD_PREC
    assert len(result.outcomes) == 1
    assert result.outcomes[0].status == "skipped"
    assert set(result.metrics) == {"detector_dim_0", "particle_dim_0"}
    for record in result.metrics.values():
        assert record["wasserstein_after"] == pytest.approx(
            record["wasserstein_before"]
        )


@pytest.mark.parametrize(
    ("n_iterations", "purity_threshold", "message"),
    [
        (0, DEFAULT_PURITY_THRESHOLD, "n_iterations"),
        (True, DEFAULT_PURITY_THRESHOLD, "n_iterations"),
        (1, STD_PREC(np.nan), "purity_threshold"),
        (1, STD_PREC(-0.1), "purity_threshold"),
        (1, STD_PREC(1.1), "purity_threshold"),
    ],
)
def test_ibu_validates_controls_before_loading_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    n_iterations: int,
    purity_threshold: STD_PREC,
    message: str,
) -> None:
    monkeypatch.setattr(
        shared,
        "load_splits",
        lambda **_kwargs: pytest.fail("loaded data before validating controls"),
    )
    _ = (tmp_path / "config.json").write_text(json.dumps(run_config_dict()))

    with pytest.raises(ValueError, match=message):
        _ = ibu.evaluate_single(
            tmp_path,
            force=False,
            n_iterations=n_iterations,
            purity_threshold=purity_threshold,
        )


def _jets_like_splits(dim: int, n: int = 64, seed: int = 51) -> DatasetSplits:
    """A `Populations` with truth, shaped like a jets run but requiring no
    Zenodo download -- see `TestParticleCurve._truthless_splits` in
    `tests/test_workflow.py` for the same construction without truth.
    """
    rng: np.random.Generator = np.random.default_rng(seed=seed)
    z_gen: EventArray = rng.normal(size=(n, dim)).astype(dtype=STD_PREC)
    x_sim: EventArray = (z_gen + rng.normal(0, 0.4, size=(n, dim))).astype(
        dtype=STD_PREC
    )
    x_data: EventArray = rng.normal(size=(n, dim)).astype(dtype=STD_PREC)
    truth: EventArray = (z_gen + rng.normal(0, 0.1, size=(n, dim))).astype(
        dtype=STD_PREC
    )
    pops: Populations = Populations.create(
        mc=Events(z_gen, x_sim), data=x_data, truth=truth
    )
    return DeconvolveDataset(batch_size=8, seed=seed).splits_from_data(
        pops.interleave()
    )


def _skip_forcing_splits(dim: int = 2, n: int = 64, seed: int = 51) -> DatasetSplits:
    """Like `_jets_like_splits`, but the second gen column is a constant.

    A constant `mc_gen` column makes `_purity_bins` return a single edge (its
    `while` loop never runs, since `edges[0] == gen.max()` from the start), so
    `unfold_variable` genuinely takes its `n_bins < 2` skip branch -- no
    monkeypatch of `_purity_bins`/`unfold_variable` involved.
    """
    rng: np.random.Generator = np.random.default_rng(seed=seed)
    z_gen: EventArray = rng.normal(size=(n, dim)).astype(dtype=STD_PREC)
    z_gen[:, 1] = STD_PREC(5.0)
    x_sim: EventArray = (z_gen + rng.normal(0, 0.4, size=(n, dim))).astype(
        dtype=STD_PREC
    )
    x_data: EventArray = rng.normal(size=(n, dim)).astype(dtype=STD_PREC)
    truth: EventArray = (z_gen + rng.normal(0, 0.1, size=(n, dim))).astype(
        dtype=STD_PREC
    )
    pops: Populations = Populations.create(
        mc=Events(z_gen, x_sim), data=x_data, truth=truth
    )
    return DeconvolveDataset(batch_size=8, seed=seed).splits_from_data(
        pops.interleave()
    )


def _run_with_ibu(
    tmp_path: Path,
    variables: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
    splits: DatasetSplits | None = None,
) -> Path:
    """A run directory with real `metrics.json`/`metrics_ibu.json` output, with
    the dataset load stubbed so the test needs no jets download.
    """
    dim: int = len(variables)
    if splits is None:
        splits = _jets_like_splits(dim)
    monkeypatch.setattr(evaluate, "load_splits", lambda *_a, **_k: splits)
    monkeypatch.setattr(shared, "load_splits", lambda *_a, **_k: splits)

    run_dir: Path = tmp_path / "run"
    config: dict[str, Any] = run_config_dict(
        dataset="jets",
        dim=dim,
        variables=list(variables),
        n_samples=64,
        batch_size=8,
        data_seed=51,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    _ = (run_dir / "config.json").write_text(data=json.dumps(config))

    generator = build_generator(dim=dim, hidden_units=4, n_layers=1)
    generator.save(artifacts_dir(run_dir) / "generator.keras")

    _ = evaluate.evaluate_run(run_dir, force=False)
    _ = ibu.evaluate_single(
        run_dir,
        purity_threshold=DEFAULT_PURITY_THRESHOLD,
        force=False,
        n_iterations=10,
    )
    return run_dir


def test_ibu_writes_its_own_timings_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`timings_ibu.json`, not `timings.json`: IBU's `data` and `evaluate`
    phases would replace the training pass's rows of the same names.
    """
    timing.enable(True)
    try:
        run_dir: Path = _run_with_ibu(tmp_path, ("m", "w"), monkeypatch)
    finally:
        timing.enable(False)

    artifacts: Path = run_dir / "artifacts"
    payload: dict[str, Any] = json.loads((artifacts / "timings_ibu.json").read_text())
    assert [p["name"] for p in payload["phases"]] == [
        "parse_config",
        "data",
        "ibu",
        "evaluate",
    ]
    assert {p["pass"] for p in payload["phases"]} == {"ibu"}
    assert not (artifacts / "timings.json").exists()


def test_ibu_and_ran_agree_on_metric_key_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same nominal format, two orders, is how a positional zip goes wrong."""
    run_dir: Path = _run_with_ibu(tmp_path, ("m", "w"), monkeypatch)

    ran_keys = list(json.loads((run_dir / "artifacts/metrics.json").read_text()))
    ibu_keys = list(json.loads((run_dir / "artifacts/metrics_ibu.json").read_text()))
    assert ibu_keys == ran_keys
    assert ibu_keys == [
        "detector_m",
        "detector_w",
        "particle_m",
        "particle_w",
        "joint",
    ]


def test_ibu_and_ran_both_record_a_joint_score_per_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report's joint table reads the same two records out of each file."""
    run_dir: Path = _run_with_ibu(tmp_path, ("m", "w"), monkeypatch)

    for name in ("metrics.json", "metrics_ibu.json"):
        joint: dict[str, dict[str, float]] = json.loads(
            (run_dir / "artifacts" / name).read_text()
        )["joint"]
        assert set(joint) == {"detector", "particle"}
        for record in joint.values():
            assert set(record) == {
                "sliced_wasserstein_before",
                "sliced_wasserstein_after",
                "sliced_wasserstein_improvement_pct",
            }
            assert all(np.isfinite(value) for value in record.values())


def test_joint_weights_are_the_normalized_product_of_the_1d_weights() -> None:
    """IBU's implied joint: the observables reweighted as if independent."""
    weights = np.array([[1.0, 2.0, 3.0, 2.0], [2.0, 1.0, 1.0, 4.0]], dtype=STD_PREC)

    joint = ibu.joint_weights(weights)

    product = np.array([2.0, 2.0, 3.0, 8.0])
    np.testing.assert_allclose(joint, product / product.mean(), rtol=1e-6)
    assert joint.dtype == STD_PREC


def test_a_refused_variable_drops_out_of_the_joint_weights() -> None:
    """A skipped variable is weight one everywhere, so a factor of one."""
    unfolded = np.array([0.5, 1.5, 1.0, 1.0], dtype=STD_PREC)
    weights = np.stack([unfolded, np.ones_like(unfolded)])

    np.testing.assert_allclose(ibu.joint_weights(weights), unfolded, rtol=1e-6)


def test_ibu_records_which_variables_it_gave_up_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 0% improvement from a skipped variable must not read as a measurement."""
    run_dir: Path = _run_with_ibu(tmp_path, ("m", "w"), monkeypatch)

    outcomes: list[dict[str, Any]] = json.loads(
        (run_dir / "artifacts/ibu_outcomes.json").read_text()
    )
    assert {o["variable_name"] for o in outcomes} == {"m", "w"}
    assert all(o["status"] in {"completed", "skipped"} for o in outcomes)
    assert all(
        set(o) == {"variable_name", "status", "n_bins", "skip_reason"} for o in outcomes
    )


def test_ibu_persists_a_skipped_variables_reason_and_bin_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The branch the outcomes file exists for, genuinely triggered.

    `skip_reason` and `n_bins` are what Task 12 renders for a variable IBU
    refused to unfold, and this is also the branch that fires on the
    project's real reference run, for `z_g`.
    """
    variables = ("m", "w")
    run_dir: Path = _run_with_ibu(
        tmp_path,
        variables,
        monkeypatch,
        splits=_skip_forcing_splits(dim=len(variables)),
    )

    outcomes: list[dict[str, Any]] = json.loads(
        (run_dir / "artifacts/ibu_outcomes.json").read_text()
    )
    by_name: dict[str, dict[str, Any]] = {o["variable_name"]: o for o in outcomes}

    assert by_name["m"]["status"] == "completed"

    skipped: dict[str, Any] = by_name["w"]
    assert skipped["status"] == "skipped"
    assert isinstance(skipped["skip_reason"], str)
    assert skipped["skip_reason"]
    assert isinstance(skipped["n_bins"], int)
    assert type(skipped["n_bins"]) is int  # not a numpy integer subclass


def test_ibu_cache_recomputes_when_outcomes_file_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`metrics_ibu.json` alone is an incomplete result, not a cache hit.

    A directory holding it without `ibu_outcomes.json` beside it -- an older
    run, or one interrupted between the two writes -- must be recomputed
    rather than treated as done, or Task 12 never gets an outcomes file short
    of `--force`.
    """
    run_dir: Path = _run_with_ibu(tmp_path, ("m", "w"), monkeypatch)
    metrics_path: Path = run_dir / "artifacts/metrics_ibu.json"
    outcomes_path: Path = run_dir / "artifacts/ibu_outcomes.json"
    assert outcomes_path.exists()

    outcomes_path.unlink()
    _ = metrics_path.write_text(
        encoding="utf-8", data="{}"
    )  # simulates the incomplete state

    _ = ibu.evaluate_single(
        run_dir,
        purity_threshold=DEFAULT_PURITY_THRESHOLD,
        force=False,
        n_iterations=10,
    )

    assert outcomes_path.exists()
    assert json.loads(metrics_path.read_text(encoding="utf-8")) != {}


def test_a_finished_pass_reads_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir: Path = _run_with_ibu(tmp_path, ("m", "w"), monkeypatch)
    before = {p: p.read_bytes() for p in (run_dir / "artifacts").glob("*ibu*.json")}

    result = ibu.read_ibu(run_dir, ("m", "w"))
    assert result is not None
    assert result.weights.shape[0] == 2
    metrics = ibu.write_ibu(run_dir, result)

    assert {p: p.read_bytes() for p in before} == before
    assert list(metrics)[-1] == "joint"
    assert ibu.read_ibu(tmp_path, ("m", "w")) is None
