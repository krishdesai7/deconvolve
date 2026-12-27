# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#     "numpy>=2.5.2",
#     "omnifold",
#     "tensorflow[and-cuda]; sys_platform == 'linux' and platform_machine == 'x86_64'",
#     "tensorflow>=2.22",
# ]
#
# [tool.uv]
# override-dependencies = [
#     "h5py>=3.11,<3.15; python_version < '3.14'",
#     "h5py~=3.15.1; python_version >= '3.14'",
# ]
# ///
# ruff: file-ignore[module-import-not-at-top-of-file]
"""
This file is inside the package but is not part of it. Nothing imports it, and
nothing can: it runs with Keras bound to the TensorFlow backend, and `deconvolve` binds
Keras to JAX. Keras binds its backend once per interpreter, hence OmniFold is a
subprocess rather than a module. `uv run` provisions the PEP 723 header above, and
`deconvolve.baselines.omnifold_host`, through an `.npz` file is the only caller.

The header encodes:

* `requires-python = ">=3.12,<3.15"`, TensorFlow publishes no 3.15 wheels.
* `tensorflow>=2.22`, the first with 3.14 wheels.
* `[and-cuda]` extra only on linux/x86_64, because it does not exist for macOS.
* `omnifold` version is frozen in `_omnifold_worker.py.lock` beside this file.
* the `h5py` overrides, which restate TensorFlow's own requirement.

In case of GPU issues, see `benchmarks/_tf_probe_worker.py`.
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from numpy.typing import NDArray

    from deconvolve.coretypes import EventArray

    # Timings have a fixed dtype in the NPZ protocol, independent of event precision.
    type Seconds = NDArray[np.single]


os.environ["KERAS_BACKEND"] = "tensorflow"
_ = os.environ.setdefault(key="TF_CPP_MIN_LOG_LEVEL", value="2")

import keras
import tensorflow as tf
from omnifold import MLP, DataLoader, MultiFold
from omnifold.net import weighted_binary_crossentropy


def _device_of(model: object) -> str:
    """TensorFlow device. If TF cannot load its CUDA libraries reports no GPU and runs
    on the CPU tens of times slower.
    """

    del model
    gpus: list[tf.config.PhysicalDevice] = tf.config.list_physical_devices("GPU")
    return gpus[0].name if gpus else "/physical_device:CPU:0"


@contextmanager
def _measure(
    seconds: Seconds | None = None,
    index: int | tuple[()] = (),
) -> Generator[Seconds, None, None]:
    """Time a scalar phase or write directly into an iteration's slot."""
    if seconds is None:
        seconds = np.empty(shape=(), dtype=np.single)
    started = time.perf_counter_ns()
    try:
        yield seconds
    finally:
        seconds[index] = (time.perf_counter_ns() - started) / 1_000_000_000


def _time_step(unfold: object, name: str, niter: int) -> Seconds:
    """MultiFold calls each step once per zero-based iteration."""
    original: Callable[[int], object] | None = getattr(unfold, name, None)
    if not callable(original):
        return np.empty(shape=0, dtype=np.single)

    seconds: Seconds = np.full(shape=niter, fill_value=np.nan, dtype=np.single)

    def timed(iteration: int) -> object:
        with _measure(seconds, iteration):
            return original(iteration)

    setattr(unfold, name, timed)
    return seconds


def run(payload: dict[str, EventArray], out_path: Path) -> None:

    # MultiFold saves and reloads its own checkpoints between iterations, and its loss
    # is not in Keras's default custom-object scope.
    keras.saving.get_custom_objects()[  # pyrefly: ignore[unknown-attribute-access]
        "weighted_binary_crossentropy"
    ] = weighted_binary_crossentropy

    with _measure() as init_seconds:
        x_data: EventArray = payload["x_data"]
        x_sim: EventArray = payload["x_sim"]
        z_gen: EventArray = payload["z_gen"]
        z_target: EventArray = payload["z_target"]

        out_dir = Path(str(object=payload["out_dir"]))
        out_dir.mkdir(parents=True, exist_ok=True)

        niter = int(payload["niter"])
        unfold: MultiFold = MultiFold(
            "omnifold_baseline",
            MLP(x_data.shape[1]),
            MLP(x_data.shape[1]),
            DataLoader(reco=x_data),
            DataLoader(reco=x_sim, gen=z_gen),
            log_folder=str(object=out_dir),
            weights_folder=str(object=out_dir / "omnifold_checkpoints"),
            niter=niter,
            epochs=int(payload["epochs"]),
            batch_size=int(payload["batch_size"]),
            verbose=False,
        )

    step1_seconds = _time_step(unfold, "RunStep1", niter)
    step2_seconds = _time_step(unfold, "RunStep2", niter)
    with _measure() as unfold_seconds:
        unfold.Unfold()

    # `model2` is the particle-level (step 2) classifier: the one that maps gen
    # features to weights, and the only one whose output is an unfolding. Step 1
    # lives at detector level and would not be applicable to `z_target`.
    with _measure() as reweight_seconds:
        weights: EventArray = (
            unfold.reweight(z_target, unfold.model2).astype(z_target.dtype).ravel()
        )
        # Match the mean-one normalization of deconvolve's weights.
        weights: EventArray = weights / weights.mean()

    np.savez(
        file=out_path,
        weights=weights,
        device=np.array(object=_device_of(model=unfold.model2)),
        tf_version=np.array(object=tf.__version__),
        init_seconds=init_seconds,
        unfold_seconds=unfold_seconds,
        reweight_seconds=reweight_seconds,
        step1_seconds=step1_seconds,
        step2_seconds=step2_seconds,
    )


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} <input.npz> <output.npz>")
    with np.load(file=sys.argv[1], allow_pickle=False) as payload:
        run(
            payload={key: payload[key] for key in payload.files},
            out_path=Path(sys.argv[2]),
        )


if __name__ == "__main__":
    main()
