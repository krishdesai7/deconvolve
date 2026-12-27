"""The OmniFold baseline, run in a quarantined subprocess.

OmniFold needs TensorFlow, which this project cannot depend on. `_omnifold_worker.py`
carries a PEP 723 header; `uv run` provisions TensorFlow in an interpreter that cannot
import `deconvolve`; the two halves exchange one `.npz` file.

This half reads a run's `config.json`, rebuilds its populations, scores a weight vector
against the same metrics `deconvolve evaluate` uses.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import tempfile
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..coretypes import ARTIFACTS_DIR, artifacts_dir, load_run_config
from ..data import check_truth
from ..evaluation import (
    apply_to_runs,
    render_metrics,
    score_populations,
)
from ..instrumentation import timing
from ._shared import cached_metrics, load_populations

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from contextlib import AbstractContextManager
    from logging import Logger
    from typing import Any, Final

    from numpy.typing import NDArray

    from ..coretypes import (
        EventArray,
        RunConfig,
        UnfoldingPopulations,
    )
    from ..coretypes.constants import OMNIFOLD_TIMING_DTYPE

    type WorkerTimings = Mapping[str, NDArray[OMNIFOLD_TIMING_DTYPE]]

logger: Logger = logging.getLogger(name=__name__)

METRICS_FILE: Final = "metrics_omnifold.json"
WEIGHTS_FILE: Final = "omnifold_weights.npz"

DEFAULT_N_ITERATIONS: Final = 3
DEFAULT_N_EPOCHS: Final = 50
DEFAULT_BATCH_SIZE: Final = 512

# Generous because it bounds a full training run on a possibly-cold environment. uv may
# resolve and download ~3.5GB of CUDA wheels on first invocation. A hung worker still
# fails the job rather than holding the allocation to its wall clock.
WORKER_TIMEOUT_SECONDS: Final = 10_800.0


def worker_script() -> AbstractContextManager[Path]:
    """A filesystem path to the worker, for the lifetime of the context.

    `uv run` needs a path on disk, which `Traversable` may not be; `as_file` extracts
    one when needed (e.g. from a zipimport). The caller must treat this as a context
    manager rather than stash the path.
    """
    # Positional: `as_file` is a `functools.singledispatch` function that dispatches on
    # the type of `args[0]` and rejects `path=`.
    return resources.as_file(
        resources.files(anchor="deconvolve") / "baselines" / "_omnifold_worker.py"
    )


def _worker_env() -> dict[str, str]:
    """Process's environment without `LD_LIBRARY_PATH`.

    TensorFlow's `[and-cuda]` extra brings its own CUDA 12, and `LD_LIBRARY_PATH` can
    put system CUDA ahead of them. Some sonames, such as `libcusparse.so.12`, are the
    same in CUDA 12 and 13, so the loader cannot tell that it has the wrong one.
    """
    env: dict[str, str] = dict(os.environ)
    _ = env.pop("LD_LIBRARY_PATH", None)
    return env


def _invoke(worker: Path, in_path: Path, out_path: Path) -> None:
    """Run the worker, translating the two failures a caller can act on."""
    # Fixed argv, no shell; the interpolated elements are paths this process created.
    # The worker's PEP723 header isolates it: uv gives a script with inline metadata its
    # own self-contained environment. `--locked` raises if the header and lock disagree;
    # Without it uv could re-resolve and rewrite the lock, changing the baseline.
    command: list[str] = [
        "uv",
        "run",
        "--no-project",
        "--locked",
        worker.as_posix(),
        in_path.as_posix(),
        out_path.as_posix(),
    ]
    try:
        completed: subprocess.CompletedProcess[str] = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            args=command,
            capture_output=True,
            text=True,
            check=False,
            env=_worker_env(),
            timeout=WORKER_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as error:
        raise RuntimeError(
            "`uv` not found on PATH. The OmniFold baseline runs its worker through "
            "`uv run`, which provisions the TensorFlow environment. Please install uv."
        ) from error

    if completed.returncode != 0:
        raise RuntimeError(
            f"The OmniFold worker exited {completed.returncode}.\n"
            f"stderr tail:\n{completed.stderr[-4000:]}"
        )


def _warn_if_on_cpu(device: str) -> None:
    """Warn, rather than error, when the worker did not get a GPU.

    The weights are still correct; a CPU run is legitimate. TensorFlow logs CUDA issues
    and continues by default, so records them for the caller to diagnose.
    """
    if "GPU" in device:
        logger.info("OmniFold worker deconvolve on %s", device)
        return
    logger.warning(
        "OmniFold worker deconvolve on %s, not a GPU. TensorFlow does not raise when "
        "it cannot load its CUDA libraries. Run benchmarks/_tf_probe_worker.py with "
        "`uv run --no-project` on the same hardware for further diagnosis.",
        device,
    )


def unfold(
    x_data: EventArray,
    x_sim: EventArray,
    z_gen: EventArray,
    z_target: EventArray,
    out_dir: Path,
    n_iterations: int,
    n_epochs: int,
    batch_size: int,
    worker: Path | None = None,
) -> EventArray:
    """Per-event weights for `z_target`, mean one, from OmniFold.

    `worker` overrides the packaged script, to allow tests to exercise this
    seam without a TensorFlow environment. Nothing in the package passes it.
    """
    with worker_script() as packaged:
        script: Path = worker if worker is not None else packaged
        with tempfile.TemporaryDirectory() as tmp:
            in_path: Path = Path(tmp) / "in.npz"
            out_path: Path = Path(tmp) / "out.npz"
            np.savez(
                file=in_path,
                x_data=x_data,
                x_sim=x_sim,
                z_gen=z_gen,
                z_target=z_target,
                niter=np.array(object=n_iterations),
                epochs=np.array(object=n_epochs),
                batch_size=np.array(object=batch_size),
                out_dir=np.array(object=out_dir.as_posix()),
            )
            _invoke(script, in_path, out_path)
            with np.load(file=out_path, allow_pickle=False) as handle:
                weights: EventArray = handle["weights"]
                device: str = (
                    str(object=handle["device"]) if "device" in handle else "unknown"
                )
                timings: WorkerTimings = {
                    key: handle[key] for key in handle.files if key.endswith("_seconds")
                }
                _record_worker_timings(timings)

    _warn_if_on_cpu(device)
    return weights


# The worker's own phases, in the order it runs them, with what each covers.
_WORKER_PHASES: Final = (
    ("init_seconds", "DataLoaders and the two MLPs"),
    ("unfold_seconds", "MultiFold.Unfold"),
    ("reweight_seconds", "evaluating weights on z_target"),
)


def _record_worker_timings(result: WorkerTimings, /) -> None:
    """Fold the worker's breakdown into this run's timing tree.

    Measured in another interpreter, so `timing.record` enters directly rather than
    wrapping a block. Called inside `with timing.phase("omnifold")`, nested under it.
    """
    for key, detail in _WORKER_PHASES:
        if key not in result:
            continue
        timing.record(key.removesuffix("_seconds"), float(result[key]), detail=detail)
        if key == "unfold_seconds":
            _record_iteration_timings(result)

    logged: list[str] = [
        f"{key.removesuffix('_seconds')}={float(result[key]):.1f}s"
        for key, _ in _WORKER_PHASES
        if key in result
    ]
    if logged:
        logger.info("OmniFold worker timings: %s", ", ".join(logged))


def _record_iteration_timings(result: WorkerTimings, /) -> None:
    """One row per MultiFold iteration per step, siblings of `unfold`.

    `timing`'s tree is one level deep so these render beside `unfold` rather than under
    it. Absent when the worker's wrapping found nothing to wrap.
    """
    for key, step, what in (
        ("step1_seconds", 1, "detector-level reweighting"),
        ("step2_seconds", 2, "particle-level reweighting"),
    ):
        if key not in result:
            continue
        for iteration, seconds in enumerate(
            iterable=np.atleast_1d(result[key]), start=1
        ):
            timing.record(f"iter{iteration}_step{step}", float(seconds), detail=what)


class OmniFoldResult(NamedTuple):
    """One weight per test MC event, and how they score."""

    weights: EventArray
    metrics: dict[str, Any]


def fit_omnifold(
    data: UnfoldingPopulations,
    variables: Sequence[str],
    *,
    n_iterations: int,
    n_epochs: int,
    batch_size: int,
    out_dir: Path | None = None,
) -> OmniFoldResult:
    """Unfold with OmniFold, and score the weights on the test split.

    `out_dir` receives the worker's own files; a temporary directory if `None`.

    Raises:
        MissingTruthError: The sample has no truth. Raised before the worker
            starts, since it can run for a long time.
    """
    _ = data.test.require_truth()
    # The weights are a function of particle-level MC only, and are evaluated on
    # the test split so nothing the unfolding was fit on is scored.
    with (
        timing.phase("omnifold", detail=f"{n_iterations = }, {n_epochs = }"),
        tempfile.TemporaryDirectory() as scratch,
    ):
        weights: EventArray = unfold(
            x_data=data.fit.data,
            x_sim=data.fit.mc.x,
            z_gen=data.fit.mc.z,
            z_target=data.test.mc.z,
            out_dir=Path(scratch) if out_dir is None else out_dir,
            n_iterations=n_iterations,
            n_epochs=n_epochs,
            batch_size=batch_size,
        )

    with timing.phase("evaluate", detail=f"{len(variables)} variables"):
        metrics: dict[str, Any] = score_populations(data.test, weights, variables)
    return OmniFoldResult(weights, metrics)


def write_omnifold(run_dir: Path, result: OmniFoldResult, /) -> None:
    """Write a finished pass into a run."""
    artifacts: Path = artifacts_dir(run_dir)
    _ = (artifacts / METRICS_FILE).write_text(
        data=json.dumps(obj=result.metrics, indent=2), encoding="utf-8"
    )
    # Keyword, not positional: np.savez names positional arrays "arr_0", and
    # workflows.train reads this file back as `["weights"]`.
    np.savez(artifacts / WEIGHTS_FILE, weights=result.weights)


def read_omnifold(run_dir: Path, /) -> OmniFoldResult | None:
    """Read back what `write_omnifold` wrote, or `None` if there is nothing."""
    metrics_path: Path = run_dir / ARTIFACTS_DIR / METRICS_FILE
    weights_path: Path = run_dir / ARTIFACTS_DIR / WEIGHTS_FILE
    if not (metrics_path.exists() and weights_path.exists()):
        return None
    with np.load(file=weights_path, allow_pickle=False) as saved:
        weights: EventArray = saved["weights"]
    return OmniFoldResult(weights, json.loads(metrics_path.read_text(encoding="utf-8")))


def evaluate_single(
    run_dir: Path,
    force: bool,
    n_iterations: int,
    n_epochs: int,
    batch_size: int,
) -> dict[str, Any]:
    """Run OmniFold on one run's dataset and save its comparison metrics."""
    out_path: Path = artifacts_dir(run_dir) / METRICS_FILE
    weights_path: Path = artifacts_dir(run_dir) / WEIGHTS_FILE

    existing: dict[str, Any] | None = cached_metrics(
        run_dir, out_path, weights_path, force=force, log=logger
    )
    if existing is not None:
        return existing

    with timing.phase("parse_config"):
        config: RunConfig = load_run_config(run_dir)
    check_truth(config, run_dir)

    logger.info(
        "\t%s: running OmniFold (niter=%d, epochs=%d).",
        run_dir.name,
        n_iterations,
        n_epochs,
    )

    detail: str = (
        f"{config.dataset.name.value} (n={config.n_samples} nature + "
        f"{config.n_samples_mc} MC, dim={config.dim})"
    )
    with timing.phase("data", detail=detail):
        data: UnfoldingPopulations = load_populations(config, run_dir)

    result: OmniFoldResult = fit_omnifold(
        data,
        config.variable_names,
        n_iterations=n_iterations,
        n_epochs=n_epochs,
        batch_size=batch_size,
        out_dir=artifacts_dir(run_dir),
    )
    write_omnifold(run_dir, result)
    metrics: dict[str, Any] = result.metrics
    logger.info(
        "%s: saved OmniFold metrics to %s and weights to %s",
        run_dir.name,
        out_path,
        weights_path,
    )
    render_metrics(f"{run_dir.name} [OmniFold]", metrics, list(config.variable_names))
    # Figures were drawn when training finished, so OmniFold needs to be added to them.
    logger.info(
        "%s: run `deconvolve report %s` to add %s to the figures and the PDF",
        run_dir.name,
        run_dir,
        "OmniFold",
    )

    timing.report()
    timing.write(
        run_dir,
        pass_name="omnifold",  # ruff: ignore[hardcoded-password-argument]
        filename="timings_omnifold.json",
    )
    return metrics


def evaluate_runs(
    run_dir: Path,
    force: bool,
    n_iterations: int,
    n_epochs: int,
    batch_size: int,
) -> None:
    apply_to_runs(
        run_dir,
        evaluate_one=lambda run_dir: evaluate_single(
            run_dir, force, n_iterations, n_epochs, batch_size
        ),
        description="evaluate with OmniFold",
        log=logger,
    )
