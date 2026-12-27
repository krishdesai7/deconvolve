"""Scoring the test sets of completed runs, before and after reweighting.

`metrics` computes the distances, `runs` rebuilds what a run was trained on, and
`tables` prints the result; this module puts them together and writes `metrics.json`.

```shell
deconvolve evaluate runs            # all runs in runs/
deconvolve evaluate runs/2026-...   # single run
deconvolve evaluate runs --force    # recompute existing
```
"""

from __future__ import annotations

import functools
import json
import logging
from typing import TYPE_CHECKING

import jax.numpy as jnp

from ..coretypes import JOINT_METRICS_KEY, artifacts_dir, load_run_config
from ..data import check_truth
from .metrics import DeviceSamples, joint_entry, metric_entry, metrics_per_dim
from .runs import apply_to_runs, get_weights, load_splits, warn_if_no_joint
from .tables import render_metrics

if TYPE_CHECKING:
    from collections.abc import Sequence
    from logging import Logger
    from pathlib import Path
    from typing import Any, Final

    from ..coretypes import (
        DatasetSplits,
        DeconvolveModel,
        EventArray,
        JointMetricRecord,
        Populations,
        RunConfig,
    )


logger: Logger = logging.getLogger(name=__name__)

METRICS_FILE: Final = "metrics.json"


def score_populations(
    test: Populations,
    weights: EventArray,
    var_names: Sequence[str],
    *,
    marginal_weights: EventArray | None = None,
) -> dict[str, Any]:
    """Score both levels with one joint weight per MC event.

    By default each marginal uses the same event weights. IBU supplies its
    independent unfoldings as (dim, n_mc) rows and uses their normalized
    product only for the joint score.
    """
    if marginal_weights is not None and marginal_weights.shape != test.mc.z.T.shape:
        raise ValueError(
            f"Expected marginal_weights shape {test.mc.z.T.shape}, "
            f"got {marginal_weights.shape}"
        )
    marginal = None if marginal_weights is None else jnp.asarray(marginal_weights)
    metrics: dict[str, Any] = {}
    joint: dict[str, JointMetricRecord] = {}
    for level, data, mc in [
        ("detector", test.data, test.mc.x),
        ("particle", test.require_truth(), test.mc.z),
    ]:
        samples = DeviceSamples.from_host(ref=data, comp=mc, weights=weights)
        before = metrics_per_dim(samples.unweighted())
        after = metrics_per_dim(samples, marginal_weights=marginal)
        for i, var in enumerate(iterable=var_names):
            metrics[f"{level}_{var}"] = metric_entry(before, after, index=i)
        joint[level] = joint_entry(samples)

    # After every per-variable entry, so the file still reads detector then
    # particle top to bottom before the joint summary.
    metrics[JOINT_METRICS_KEY] = joint
    return metrics


def score_run(
    g: DeconvolveModel, splits: DatasetSplits, variables: Sequence[str]
) -> dict[str, Any]:
    """Score a generator on the test split it never saw.

    Raises:
        MissingTruthError: The sample has no truth.
    """
    test: Populations = splits.test.as_arrays().partition()
    _ = test.require_truth()
    return score_populations(test, get_weights(g, z_gen=test.mc.z), variables)


def write_metrics(run_dir: Path, metrics: dict[str, Any], /) -> Path:
    """Write a run's scores to its `metrics.json`."""
    path: Path = artifacts_dir(run_dir) / METRICS_FILE
    _ = path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path


def evaluate_run(run_dir: Path, force: bool) -> dict[str, Any]:
    """Evaluate a single run directory."""
    out_path: Path = artifacts_dir(run_dir) / METRICS_FILE

    if out_path.exists() and not force:
        logger.info("%s: metrics.json exists, skipping (use --force)", run_dir.name)
        existing: dict[str, Any] = json.loads(s=out_path.read_text(encoding="utf-8"))
        warn_if_no_joint(
            run_name=run_dir.name, filename=out_path.name, metrics=existing
        )
        return existing

    # Imported here, not at module scope, so this module stays keras-free on import.
    from ..training.models import load_model

    config: RunConfig = load_run_config(run_dir)
    check_truth(config, run_dir)
    logger.info("%s: loading model and data...", run_dir.name)
    g: DeconvolveModel = load_model(artifacts_dir(run_dir) / "generator.keras")

    splits: DatasetSplits = load_splits(config, run_dir)
    var_names: list[str] = list(config.variable_names)
    metrics: dict[str, Any] = score_run(g, splits, var_names)

    _ = write_metrics(run_dir, metrics)
    logger.info("%s: saved metrics to %s", run_dir.name, out_path)
    render_metrics(run_dir.name, metrics, var_names)
    return metrics


def evaluate_runs(run_dir: Path, force: bool) -> None:
    """Compute distance metrics for completed runs.

    Args:
        run_dir: Path to a single run or a directory containing multiple runs.
        force: Recompute even if metrics.json already exists.
    """
    apply_to_runs(
        run_dir,
        evaluate_one=functools.partial(evaluate_run, force=force),
        description="evaluate",
        log=logger,
    )
