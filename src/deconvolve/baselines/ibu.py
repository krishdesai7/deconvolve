"""IBU (Iterative Bayesian Unfolding) baseline to compare with Deconvolve.

It is a simple unfolding method that uses a Bayesian approach to unfold the
data. IBU performs 1D per-variable unfolding with purity-based automatic
binning. It builds the response matrix from MC, unfolds data, and converts the
result to per-event weights for evaluation with the same metrics as Deconvolve.

```shell
deconvolve baseline ibu runs/2026-...
deconvolve baseline ibu runs  # all runs
```
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..coretypes import (
    ARTIFACTS_DIR,
    EXTENDED_PRECISION,
    JOINT_METRICS_KEY,
    STANDARD_PRECISION,
    IBUResult,
    VariableOutcome,
    artifacts_dir,
    load_run_config,
)
from ..data import check_truth
from ..evaluation import (
    DeviceSamples,
    apply_to_runs,
    joint_entry,
    render_metrics,
)
from ..evaluation.metrics import metric_entry, metrics_per_dim
from ..instrumentation import timing
from ..training import EPS
from ._shared import cached_metrics, load_populations

if TYPE_CHECKING:
    from collections.abc import Sequence
    from logging import Logger
    from pathlib import Path
    from typing import Any, Final

    from numpy._typing import _DTypeLikeFloat
    from numpy.typing import NDArray

    from ..coretypes import (
        EventArray,
        JointMetricRecord,
        MetricRecord,
        Populations,
        RunConfig,
        UnfoldingPopulations,
    )

logger: Logger = logging.getLogger(name=__name__)

METRICS_FILE: Final = "metrics_ibu.json"
OUTCOMES_FILE: Final = "ibu_outcomes.json"
WEIGHTS_FILE: Final = "ibu_weights.npz"


@dataclass(frozen=True, eq=False, slots=True)
class _BinnedReweighting:
    """A per-bin correction, learned from one population and applied to another.

    IBU produces one multiplicative factor per bin of the particle-level axis.
    It is fit on train+val and applied to the held-out test split.
    """

    edges: EventArray
    bin_weights: EventArray

    def weights_for(self, gen: EventArray) -> EventArray:
        """Per-event weights for particle-level values `gen`, mean one."""
        return _normalize_weights(self.bin_weights[_assign_bins(gen, self.edges)])


@dataclass(frozen=True, eq=False, slots=True)
class VariableUnfolding:
    """One variable's reweighting, or `None` where it could not be fit."""

    reweighting: _BinnedReweighting | None
    outcome: VariableOutcome

    def weights_for(self, gen: EventArray) -> EventArray:
        if self.reweighting is None:
            return np.ones(gen.shape[0], dtype=gen.dtype)
        return self.reweighting.weights_for(gen)


def _assign_bins(values: EventArray, edges: EventArray, /) -> NDArray[np.intp]:
    """Assign every value to a saturated bin.

    Underflow enters the first bin; overflow enters the last bin, so every finite input
    value is binned.
    """
    if values.ndim != 1 or not np.all(a=np.isfinite(values)):
        raise ValueError("bin values must be a finite one-dimensional array")
    if edges.ndim != 1 or edges.size < 2 or not np.all(a=np.diff(a=edges) > 0):
        raise ValueError("bin edges must be a strictly increasing 1D array")
    n_bins: int = edges.size - 1
    return (
        np.clip(a=np.digitize(x=values, bins=edges), a_min=1, a_max=n_bins) - 1
    ).astype(dtype=np.intp, copy=False)


def _bin_counts(indices: NDArray[np.intp], n_bins: int, /) -> NDArray[np.intp]:
    """Count saturated assignments while preserving every assigned event."""
    if n_bins < 1 or indices.ndim != 1:
        raise ValueError("bin indices must be one-dimensional with n_bins >= 1")
    if np.any(a=(indices < 0) | (indices >= n_bins)):
        raise ValueError("bin index outside configured range")
    return np.bincount(indices, minlength=n_bins)


def _unfolded_to_bin_weights(unfolded: EventArray, prior: EventArray) -> EventArray:
    if (
        unfolded.ndim != 1
        or prior.ndim != 1
        or unfolded.size == 0
        or unfolded.shape != prior.shape
    ):
        raise ValueError(
            "unfolded and prior must have matching nonempty one-dimensional shapes"
        )
    if not np.all(a=np.isfinite(unfolded)) or not np.all(a=np.isfinite(prior)):
        raise ValueError("unfolded and prior must be finite")
    if np.any(a=unfolded < 0) or np.any(a=prior < 0):
        raise ValueError("unfolded and prior must be nonnegative")
    zero_prior_mass: NDArray[np.bool] = (prior == 0) & (unfolded > EPS)
    if np.any(a=zero_prior_mass):
        raise ValueError("unfolded mass in a zero-prior bin")

    weights: EventArray = np.zeros_like(a=unfolded)
    _ = np.divide(unfolded, prior, out=weights, where=prior > 0)
    return weights


def _normalize_weights(weights: EventArray) -> EventArray:
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("weights must be a nonempty one-dimensional vector")
    if not np.all(a=np.isfinite(weights)):
        raise ValueError("weights must be finite")
    if np.any(a=weights < 0):
        raise ValueError("weights must be nonnegative")

    mean: STANDARD_PRECISION = np.mean(a=weights)
    if not np.isfinite(mean) or mean <= 0:
        raise ValueError("weights mean must be finite and strictly positive")

    normalized: EventArray = np.divide(weights, mean)
    if not np.all(a=np.isfinite(normalized)) or np.any(a=normalized < 0):
        raise ValueError("normalized weights must be finite and nonnegative")
    if not np.isclose(a=normalized.mean(), b=1.0):
        raise ValueError("normalized weights must have mean one")
    return normalized


def _next_pure_edge(
    gen_sorted: EventArray,
    upper_sorted: EventArray,
    lower_by_upper: EventArray,
    lo: STANDARD_PRECISION,
    gen_max: STANDARD_PRECISION,
    purity_threshold: STANDARD_PRECISION,
    n_candidates: int = 100,
) -> STANDARD_PRECISION | None:
    """Find the first candidate edge whose bin exceeds the purity threshold.

    Returns:
        The edge, or `None` if no candidate between `lo` and `gen_max` gives
        a bin pure enough.
    """
    if n_candidates <= 0:
        raise ValueError("n_candidates must be positive")

    candidates: EventArray = np.linspace(
        start=lo + 1 / n_candidates,
        stop=gen_max,
        num=n_candidates,
        dtype=gen_sorted.dtype,
    )

    # Denominator = count(lo <= gen < candidate) for every candidate.
    truth_start: np.intp = np.searchsorted(a=gen_sorted, v=lo, side="left")
    truth_stop: NDArray[np.intp] = np.searchsorted(
        a=gen_sorted, v=candidates, side="left"
    )
    n_truth: NDArray[np.intp] = truth_stop - truth_start

    # Because upper_sorted is ordered, the first k elements are precisely
    # those for which max(gen, reco) < candidates[j].
    upper_stop: NDArray[np.intp] = np.searchsorted(
        a=upper_sorted, v=candidates, side="left"
    )

    # Among those elements, count the ones satisfying min(gen, reco) >= lo.
    prefix: NDArray[np.ulong] = np.empty(shape=lower_by_upper.size + 1, dtype=np.ulong)
    prefix[0] = 0
    _ = np.cumsum(
        a=lower_by_upper >= lo,
        dtype=np.ulong,
        out=prefix[1:],
    )
    n_both: NDArray[np.ulong] = prefix[upper_stop]

    purity: EventArray = np.zeros(shape=n_candidates, dtype=STANDARD_PRECISION)
    _ = np.divide(
        n_both,
        n_truth,
        out=purity,
        where=n_truth != 0,
    )

    resolved: NDArray[np.bool] = (n_truth != 0) & (purity > purity_threshold)
    qualifying: NDArray[np.intp] = np.flatnonzero(a=resolved)
    if qualifying.size == 0:
        return None

    return STANDARD_PRECISION(candidates[qualifying[0]])


def _purity_bins(
    gen: EventArray,
    sim: EventArray,
    purity_threshold: STANDARD_PRECISION,
    max_bins: int = 50,
) -> EventArray:
    """Determine bin edges where purity exceeds the threshold."""
    if gen.ndim != 1 or sim.ndim != 1:
        raise ValueError("gen and sim must be one-dimensional")
    if gen.shape != sim.shape:
        raise ValueError("gen and sim must have the same shape")
    if gen.size == 0:
        raise ValueError("gen and sim must not be empty")
    if max_bins <= 0:
        raise ValueError("max_bins must be positive")

    gen_sorted: EventArray = np.sort(a=gen)

    lower: EventArray = np.minimum(gen, sim)
    upper: EventArray = np.maximum(gen, sim)

    upper_order: NDArray[np.intp] = np.argsort(a=upper)
    upper_sorted: EventArray = upper[upper_order]
    lower_by_upper: EventArray = lower[upper_order]

    # max_bins bins require at most max_bins + 1 edges.
    edges: EventArray = np.empty(shape=max_bins + 1, dtype=gen.dtype)
    edges[0] = gen.min()
    n_edges = 1

    gen_max: Final = gen.max()
    while n_edges <= max_bins and edges[n_edges - 1] < gen_max:
        edge: STANDARD_PRECISION | None = _next_pure_edge(
            gen_sorted,
            upper_sorted,
            lower_by_upper,
            lo=edges[n_edges - 1],
            gen_max=gen_max,
            purity_threshold=purity_threshold,
        )
        if edge is None:
            break

        edges[n_edges] = edge
        n_edges += 1

    return edges[:n_edges]


def _build_response(
    gen_bins: NDArray[np.intp],
    sim_bins: NDArray[np.intp],
    n_bins: int,
    dtype: _DTypeLikeFloat,
    /,
) -> EventArray:
    """Build row-normalized response matrix R[t,r] = P(reco=r | truth=t)."""
    response: EventArray = np.zeros(shape=(n_bins, n_bins), dtype=dtype)
    np.add.at(response, (gen_bins, sim_bins), 1)
    row_sums: EventArray = response.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    response /= row_sums
    return response


def _ibu(
    prior: EventArray,
    data_hist: EventArray,
    response: EventArray,
    n_iterations: int,
    strict: bool = False,
) -> EventArray:
    """Iterative Bayesian Unfolding.

    Args:
        prior: Initial truth estimate (MC gen histogram), shape `(n_bins,)`.
        data_hist: Observed reco-level measured histogram, shape `(n_bins,)`.
        response: `R[t, r] = P(sim=r | gen=t)`, shape `(n_bins, n_bins)`.
        n_iterations: Number of unfolding iterations.
        strict: If True, raise an error if the observed data has zero support under the
        response and prior. If False, return zero weights for such events.

    Returns:
        Unfolded truth histogram, shape `(n_bins,)`.
    """
    posterior: EventArray = prior.copy()

    for _ in range(n_iterations):
        marginal: EventArray = response.T @ posterior
        unsupported: NDArray[np.bool] = (marginal == 0) & (data_hist != 0)
        if strict and np.any(a=unsupported):
            raise ValueError(
                "Observed data has zero support under the response and prior"
            )
        # `out=` makes the value of the skipped entries zero.
        likelihood: EventArray = np.zeros_like(a=posterior)
        _ = np.divide(
            data_hist,
            marginal,
            out=likelihood,
            where=marginal != 0,
        )
        posterior *= response @ likelihood
    return posterior


def unfold_variable(
    variable_name: str,
    n_iterations: int,
    purity_threshold: STANDARD_PRECISION,
    mc_gen: EventArray,
    mc_sim: EventArray,
    observed: EventArray,
) -> VariableUnfolding:
    """Fit one variable's reweighting.

    Takes one column each of `Populations`: `mc.z`, `mc.x` and `data`, i.e. what a real
    measurement has access to. Hence `truth` is not among included. Where purity binning
    yields fewer than two bins there is nothing to fit, so the reweighting is `None` and
    `weights_for` returns ones.

    Args:
        variable_name: The variable being unfolded, for logging and the outcome record.
        mc_gen: One column of `mc.z`, the generated particle level.
        mc_sim: One column of `mc.x`, row-aligned with `mc_gen`; used to construct the
            response matrix.
        observed: The same column of `data`, the measurement. `truth` is not included.
        n_iterations: Number of unfolding iterations.
        purity_threshold: The purity threshold for automatic binning.

    Returns:
        A `VariableUnfolding`, which pairs the reweighting with a `VariableOutcome`
        recording whether the fit was successful. Its `weights_for(gen)` gives per-event
        weights for whichever sample is being scored.
    """
    dtype: np.dtype[STANDARD_PRECISION] = mc_gen.dtype
    bins: EventArray = _purity_bins(mc_gen, mc_sim, purity_threshold)
    n_bins: int = bins.size - 1
    if n_bins < 2:
        logger.warning("%s: only %d bin(s), skipping", variable_name, n_bins)
        return VariableUnfolding(
            reweighting=None,
            outcome=VariableOutcome(
                variable_name,
                "skipped",
                n_bins,
                skip_reason="fewer than two purity bins",
            ),
        )

    mc_gen_bins: NDArray[np.intp] = _assign_bins(mc_gen, bins)
    mc_sim_bins: NDArray[np.intp] = _assign_bins(mc_sim, bins)
    observed_bins: NDArray[np.intp] = _assign_bins(observed, bins)

    response: EventArray = _build_response(mc_gen_bins, mc_sim_bins, n_bins, dtype)
    prior: EventArray = _bin_counts(mc_gen_bins, n_bins).astype(dtype)
    data_hist: EventArray = _bin_counts(observed_bins, n_bins).astype(dtype)
    # Accumulated in extended precision: integer counts that standard precision may stop
    # representing past a point which would fail the comparison on sample size alone.
    prior_count: EXTENDED_PRECISION = prior.sum(dtype=EXTENDED_PRECISION)
    if prior_count != mc_gen.size:
        raise ValueError(
            "prior/response population count mismatch: "
            f"actual={prior_count}, expected={mc_gen.size}"
        )
    observed_count: EXTENDED_PRECISION = data_hist.sum(dtype=EXTENDED_PRECISION)
    if observed_count != observed.size:
        raise ValueError(
            "observed/data population count mismatch: "
            f"actual={observed_count}, expected={observed.size}"
        )

    unfolded: EventArray = _ibu(prior, data_hist, response, n_iterations)
    logger.info("%s: %d bins, %d iterations", variable_name, n_bins, n_iterations)
    return VariableUnfolding(
        reweighting=_BinnedReweighting(
            edges=bins,
            bin_weights=_unfolded_to_bin_weights(unfolded, prior),
        ),
        outcome=VariableOutcome(variable_name, "completed", n_bins),
    )


def joint_weights(weights: EventArray) -> EventArray:
    """One weight per event from IBU's `(dim, n)` per-variable weights.

    IBU unfolds each variable on its own, so it never produces a joint reweighting; the
    product of its 1D weights, renormalized, is the joint it implicitly assumes. The
    observables are reweighted as if independent.

    A variable IBU refused to unfold carries weight one everywhere and drops out of the
    product. The product is computed in extended precision: a large number of variables
    can leave standard precision's range before the normalization brings them back.
    """
    product: NDArray[EXTENDED_PRECISION] = np.prod(
        a=weights, axis=0, dtype=EXTENDED_PRECISION
    )
    return _normalize_weights(
        weights=(product / product.mean()).astype(STANDARD_PRECISION)
    )


def evaluate_dimension(
    reference: EventArray,
    comparison: EventArray,
    weights: EventArray,
) -> MetricRecord:
    """Score one dimension before and after reweighting `comparison`."""
    after: DeviceSamples = DeviceSamples.from_host(reference, comparison, weights)
    return metric_entry(
        before=metrics_per_dim(samples=after.unweighted()),
        after=metrics_per_dim(samples=after),
        index=0,
    )


def evaluate_joint(
    test: Populations, weights: EventArray
) -> dict[str, JointMetricRecord]:
    """Both levels' joint (sliced Wasserstein) records, for `JOINT_METRICS_KEY`.

    `weights` is one weight per test event, applied to every observable.
    """
    return {
        "detector": joint_entry(
            samples=DeviceSamples.from_host(test.data, test.mc.x, weights)
        ),
        "particle": joint_entry(
            samples=DeviceSamples.from_host(test.require_truth(), test.mc.z, weights)
        ),
    }


def _check_controls(n_iterations: int, purity_threshold: STANDARD_PRECISION, /) -> None:
    if type(n_iterations) is not int or n_iterations <= 0:
        raise ValueError("n_iterations must be a positive integer")
    if not np.isfinite(purity_threshold) or not 0 <= purity_threshold <= 1:
        raise ValueError("purity_threshold must be finite and between zero and one")


def fit_ibu(
    data: UnfoldingPopulations,
    variables: Sequence[str],
    *,
    n_iterations: int,
    purity_threshold: STANDARD_PRECISION,
) -> IBUResult:
    """Unfold each variable on its own, and score the weights on the test split.

    Raises:
        MissingTruthError: The sample has no truth. Raised before anything is
            fitted.
    """
    _check_controls(n_iterations, purity_threshold)
    fit, test = data
    test_truth: EventArray = test.require_truth()
    names: tuple[str, ...] = tuple(variables)
    dim: int = len(names)
    weights: EventArray = np.empty(shape=(dim, len(test.mc)), dtype=STANDARD_PRECISION)
    detector: dict[str, MetricRecord] = {}
    particle: dict[str, MetricRecord] = {}
    outcomes: list[VariableOutcome] = []

    # Two loops so the unfolding and the scoring are timed apart
    with timing.phase("ibu", detail=f"niter={n_iterations}"):
        for dimension, variable_name in enumerate(iterable=names):
            unfolding: VariableUnfolding = unfold_variable(
                variable_name,
                n_iterations,
                purity_threshold,
                mc_gen=fit.mc.z[:, dimension],
                mc_sim=fit.mc.x[:, dimension],
                observed=fit.data[:, dimension],
            )
            weights[dimension] = unfolding.weights_for(gen=test.mc.z[:, dimension])
            outcomes.append(unfolding.outcome)

    with timing.phase("evaluate", detail=f"{dim} variables"):
        for dimension, variable_name in enumerate(iterable=names):
            detector[f"detector_{variable_name}"] = evaluate_dimension(
                test.data[:, dimension],
                test.mc.x[:, dimension],
                weights[dimension],
            )
            particle[f"particle_{variable_name}"] = evaluate_dimension(
                test_truth[:, dimension],
                test.mc.z[:, dimension],
                weights[dimension],
            )
        joint: dict[str, JointMetricRecord] = evaluate_joint(
            test, joint_weights(weights)
        )

    # Every detector entry, then every particle entry, matching the key order
    # `evaluation.evaluate_run` writes to metrics.json.
    metrics: dict[str, MetricRecord] = detector | particle

    return IBUResult(
        metrics,
        names,
        weights,
        joint,
        outcomes=tuple(outcomes),
    )


def ibu_metrics(result: IBUResult, /) -> dict[str, Any]:
    """The mapping `metrics_ibu.json` holds, laid out as `metrics.json` is."""
    return {**result.metrics, JOINT_METRICS_KEY: result.joint}


def write_ibu(run_dir: Path, result: IBUResult, /) -> dict[str, Any]:
    """Write a finished pass into a run, and return its metrics."""
    artifacts: Path = artifacts_dir(run_dir)
    metrics: dict[str, Any] = ibu_metrics(result)
    _ = (artifacts / METRICS_FILE).write_text(
        data=json.dumps(obj=metrics, indent=2), encoding="utf-8"
    )
    _ = (artifacts / OUTCOMES_FILE).write_text(
        data=json.dumps(obj=[asdict(obj=o) for o in result.outcomes], indent=2),
        encoding="utf-8",
    )
    np.savez(
        file=artifacts / WEIGHTS_FILE,
        allow_pickle=False,
        **{
            f"weights_{i}": weights for i, weights in enumerate(iterable=result.weights)
        },
    )
    return metrics


def read_ibu(run_dir: Path, variables: Sequence[str], /) -> IBUResult | None:
    """Read back what `write_ibu` wrote, or `None` if IBU has not finished here."""
    artifacts: Path = run_dir / ARTIFACTS_DIR
    paths: list[Path] = [
        artifacts / name for name in (METRICS_FILE, OUTCOMES_FILE, WEIGHTS_FILE)
    ]
    if not all(path.exists() for path in paths):
        return None
    metrics_path, outcomes_path, weights_path = paths
    metrics: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8"))
    joint: dict[str, JointMetricRecord] = metrics.pop(JOINT_METRICS_KEY, {})
    outcomes: list[dict[str, Any]] = json.loads(
        outcomes_path.read_text(encoding="utf-8")
    )
    with np.load(file=weights_path, allow_pickle=False) as saved:
        weights: EventArray = np.stack(
            [saved[f"weights_{i}"] for i in range(len(variables))]
        )
    return IBUResult(
        metrics=metrics,
        variable_names=tuple(variables),
        weights=weights,
        joint=joint,
        outcomes=tuple(VariableOutcome(**outcome) for outcome in outcomes),
    )


def evaluate_single(
    run_dir: Path,
    purity_threshold: STANDARD_PRECISION,
    force: bool,
    n_iterations: int,
) -> dict[str, Any]:
    """Run IBU on a single run's dataset and save comparison metrics. It fits on
    train+val, then scores the held-out test split with the result.

    The cache hit requires both `metrics_ibu.json` and `ibu_outcomes.json` to
    exist. Missing either file is treated as a cache miss and recomputes both.
    """
    out_path: Path = artifacts_dir(run_dir) / METRICS_FILE
    outcomes_path: Path = artifacts_dir(run_dir) / OUTCOMES_FILE

    existing: dict[str, Any] | None = cached_metrics(
        run_dir, out_path, outcomes_path, force=force, log=logger
    )
    if existing is not None:
        return existing

    with timing.phase("parse_config"):
        config: RunConfig = load_run_config(run_dir)
    # Both before the data is loaded, which can take a while.
    _check_controls(n_iterations, purity_threshold)
    check_truth(config, run_dir)
    if out_path.exists() and not outcomes_path.exists():
        logger.info(
            "%s: metrics_ibu.json exists but ibu_outcomes.json is missing, "
            "recomputing both",
            run_dir.name,
        )
    logger.info(
        "%s: running IBU (niter=%d, purity=%.4f)...",
        run_dir.name,
        n_iterations,
        purity_threshold,
    )
    detail: str = (
        f"{config.dataset.value} (n={config.n_samples} nature + "
        f"{config.n_samples_mc} MC, dim={config.dim})"
    )
    with timing.phase("data", detail=detail):
        data: UnfoldingPopulations = load_populations(config, run_dir)
    result: IBUResult = fit_ibu(
        data,
        config.variable_names,
        n_iterations=n_iterations,
        purity_threshold=purity_threshold,
    )
    metrics: dict[str, Any] = write_ibu(run_dir, result)
    logger.info(
        "%s: saved IBU metrics to %s and weights to %s",
        run_dir.name,
        out_path,
        artifacts_dir(run_dir) / WEIGHTS_FILE,
    )
    render_metrics(f"{run_dir.name} [IBU]", metrics, list(result.variable_names))
    # The figures were drawn when training finished, before this baseline existed.
    logger.info(
        "%s: run `deconvolve report %s` to add %s to the figures and the PDF",
        run_dir.name,
        run_dir,
        "IBU",
    )

    timing.report()
    timing.write(
        run_dir,
        pass_name="ibu",  # ruff: ignore[hardcoded-password-argument]
        filename="timings_ibu.json",
    )
    return metrics


def evaluate_runs(
    run_dir: Path,
    force: bool,
    n_iterations: int,
    purity_threshold: STANDARD_PRECISION,
) -> None:
    """Run the IBU baseline on completed Deconvolve runs.

    Args:
        run_dir: A single run, or a directory of runs.
        force: Recompute even if `metrics_ibu.json` exists.
        n_iterations: Number of IBU iterations.
        purity_threshold: Purity threshold for automatic binning.
    """
    apply_to_runs(
        run_dir,
        evaluate_one=lambda run_dir: evaluate_single(
            run_dir,
            purity_threshold,
            force,
            n_iterations,
        ),
        description="evaluate with IBU",
        log=logger,
    )
