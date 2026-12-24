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
"""
This file is inside the package but is not part of it. Nothing imports it, and
nothing can: it runs with Keras bound to the TensorFlow backend, and `deconvolve` binds
Keras to JAX. Keras binds its backend once per interpreter, hence OmniFold is a
subprocess rather than a module. `uv run` provisions the PEP 723 header above, and
`deconvolve.baselines.omnifold_host`, through an `.npz` file is the only caller.

The header encodes:

* `requires-python = ">=3.12,<3.15"`, the project's own range. The upper bound is
  required because TensorFlow publishes no 3.15 wheels.
* `tensorflow>=2.22`, the version checked on Perlmutter without a CUDA module, and
  the first with 3.14 wheels.
* `[and-cuda]` extra only on linux/x86_64, because it does not exist for macOS.
* `omnifold` without a bound, because the version is frozen in
  `_omnifold_worker.py.lock` beside this file. The host runs with `--locked`, so
  changing the baseline's version takes a deliberate, committed lock upgrade.
* the `h5py` overrides, which restate TensorFlow's own requirement. It differs by
  wheel, and a lock reads only one wheel's metadata, so without them the lock
  picks an `h5py` that has no 3.14 wheel.

No CUDA module is needed: `[and-cuda]` brings the CUDA 12 libraries, and the host
removes `LD_LIBRARY_PATH` so that a system CUDA cannot shadow them. If TF still
finds no GPU it runs on the CPU without raising, so the device is written into the
result and the host warns about it. `benchmarks/_tf_probe_worker.py` diagnoses it.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from deconvolve.coretypes import EventArray


os.environ["KERAS_BACKEND"] = "tensorflow"
_ = os.environ.setdefault(key="TF_CPP_MIN_LOG_LEVEL", value="2")


def _device_of(model: object) -> str:
    """TensorFlow device. If TF cannot load its CUDA libraries reports no GPU and runs
    on the CPU tens of times slower.
    """
    import tensorflow as tf

    del model
    gpus: list[tf.config.PhysicalDevice] = tf.config.list_physical_devices("GPU")
    return gpus[0].name if gpus else "/physical_device:CPU:0"


def _timed_steps(unfold: object) -> tuple[list[float], list[float]]:
    """Wrap `RunStep1`/`RunStep2` so each iteration reports its own duration
    since OmniFold exposes no timing of its own. MultiFold's two steps are not symmetric
    in time cost.
    """
    step1: list[float] = []
    step2: list[float] = []

    for name, into in (("RunStep1", step1), ("RunStep2", step2)):
        original: Callable[[int], object] | None = getattr(unfold, name, None)
        if not callable(original):
            continue

        def timed(
            iteration: int,
            _original: Callable[[int], object] = original,
            _into: list[float] = into,
        ) -> object:
            started: float = time.perf_counter()
            try:
                return _original(iteration)
            finally:
                _into.append(time.perf_counter() - started)

        setattr(unfold, name, timed)

    return step1, step2


def run(payload: dict[str, EventArray], out_path: Path) -> None:
    import keras
    from omnifold import MLP, DataLoader, MultiFold
    from omnifold.net import weighted_binary_crossentropy

    # MultiFold saves and reloads its own checkpoints between iterations, and the
    # loss it compiled with is not in Keras's default custom-object scope.
    keras.saving.get_custom_objects()[  # pyrefly: ignore[unknown-attribute-access]
        "weighted_binary_crossentropy"
    ] = weighted_binary_crossentropy

    started: float = time.perf_counter()
    x_data: EventArray = payload["x_data"]
    x_sim: EventArray = payload["x_sim"]
    z_gen: EventArray = payload["z_gen"]
    z_target: EventArray = payload["z_target"]

    out_dir = Path(str(object=payload["out_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    unfold: MultiFold = MultiFold(
        "omnifold_baseline",
        MLP(x_data.shape[1]),
        MLP(x_data.shape[1]),
        DataLoader(reco=x_data),
        DataLoader(reco=x_sim, gen=z_gen),
        log_folder=str(object=out_dir),
        weights_folder=str(object=out_dir / "omnifold_checkpoints"),
        niter=int(payload["niter"]),
        epochs=int(payload["epochs"]),
        batch_size=int(payload["batch_size"]),
        verbose=False,
    )
    init_seconds: float = time.perf_counter() - started

    step1_seconds, step2_seconds = _timed_steps(unfold)
    unfold_started: float = time.perf_counter()
    unfold.Unfold()
    unfold_seconds: float = time.perf_counter() - unfold_started

    # `model2` is the particle-level (step 2) classifier: the one that maps gen
    # features to weights, and the only one whose output is an unfolding. Step 1
    # lives at detector level and would not be applicable to `z_target`.
    reweight_started: float = time.perf_counter()
    weights: EventArray = (
        unfold.reweight(z_target, unfold.model2).astype(z_target.dtype).ravel()
    )
    # Mean one, matching the normalization `deconvolve`'s own weights carry, so the two
    # are comparable without the caller rescaling either.
    weights: EventArray = weights / weights.mean()
    reweight_seconds: float = time.perf_counter() - reweight_started

    np.savez(
        file=out_path,
        weights=weights,
        device=np.array(object=_device_of(model=unfold.model2)),
        tf_version=np.array(object=__import__(name="tensorflow").__version__),
        init_seconds=np.array(object=init_seconds),
        unfold_seconds=np.array(object=unfold_seconds),
        reweight_seconds=np.array(object=reweight_seconds),
        step1_seconds=np.asarray(a=step1_seconds, dtype=np.double),
        step2_seconds=np.asarray(a=step2_seconds, dtype=np.double),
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
