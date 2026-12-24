# ruff: file-ignore[module-import-not-at-top-of-file]

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from typing import Final

    from deconvolve.coretypes import DatasetSplits, EventArray
    from deconvolve.training.engine import TrainResult
    from jax import Array as JaxArray
    from numpy.typing import NDArray


if len(sys.argv) < 3:
    raise SystemExit("usage: precision.py <float32|float64> <seed>")
DTYPE: Final[str] = sys.argv[1]
if DTYPE not in {"float32", "float64"}:
    raise SystemExit(f"usage: precision.py <float32|float64> <seed>; got {DTYPE!r}")
SEED: Final[int] = int(sys.argv[2])

# All three must be set before keras or jax load anywhere. This is the whole reason
# the dtype is a process argument rather than a function parameter.
os.environ["KERAS_BACKEND"] = "jax"
os.environ["JAX_ENABLE_X64"] = str(object=int(DTYPE == "float64"))
# Keras caps every op's result at 32 bits by default, whatever JAX allows, so
# float64 weights alone would still give float32 network outputs.
os.environ["KERAS_X64_MODE"] = "explicit_x64" if DTYPE == "float64" else "off"

import deconvolve  # ruff: ignore[unused-import] -- import order is load-bearing; see above
import deconvolve.training.engine as engine_module
import numpy as np
from deconvolve.coretypes import (
    Events,
    Populations,
)
from deconvolve.data import DeconvolveDataset
from deconvolve.data.device import TrainSplit
from scipy.stats import (
    wasserstein_distance,
)

N_SAMPLES: int = 200_000
DIM: int = 6
EPOCHS: int = 40
REPO_ROOT: Path = Path(__file__).resolve().parents[1]


def _pin_events_to(scalar: type[np.double | np.single], /) -> None:
    """Move the package's event dtype pin to `scalar`, for this process only.

    `EVENT_DTYPE` is imported by name, so every loaded module holds its own
    copy and all of them have to move. Missing `data.device` would be silent:
    it casts to the pin on the way to the accelerator, so the float64 arm would
    train on float32 events. `training.models` reads the pin when it builds a
    layer, so this moves the weights too.
    """
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] == "deconvolve" and hasattr(module, "EVENT_DTYPE"):
            vars(module)["EVENT_DTYPE"] = scalar


def _check_precision(
    splits: DatasetSplits,
    scalar: type[np.double | np.single],
    /,
) -> None:
    """Refuse to report a precision that training would not run at."""
    split: TrainSplit = TrainSplit.from_zxy(splits.train.as_arrays())
    arrays: dict[str, JaxArray] = {
        "z": split.z,
        "x": split.x,
        "y": split.y,
        "g(z)": engine_module.build_generator(dim=DIM)(split.z[:1]),
    }
    for name, array in arrays.items():
        if array.dtype != scalar:
            raise RuntimeError(f"{name} is {array.dtype} in training, not {DTYPE}")


def main() -> None:
    scalar: type[np.double | np.single] = np.double if DTYPE == "float64" else np.single
    _pin_events_to(scalar)

    rng: np.random.Generator = np.random.default_rng(seed=0)
    z_true: NDArray[scalar] = rng.normal(size=(N_SAMPLES, DIM)).astype(dtype=scalar)
    z_gen: NDArray[scalar] = rng.normal(loc=0.5, size=(N_SAMPLES, DIM)).astype(
        dtype=scalar
    )
    # This benchmark deliberately runs the pipeline at float64 as well, so the
    # arrays here can be wider than `EventArray`, which stays float32 for the
    # type checkers. The casts are the measurement, not a mistake.
    pops = Populations(
        mc=Events(
            z=cast("EventArray", z_gen),
            x=cast(
                "EventArray",
                (z_gen + 0.5 * rng.normal(size=(N_SAMPLES, DIM))).astype(dtype=scalar),
            ),
        ),
        data=cast(
            "EventArray",
            (z_true + 0.5 * rng.normal(size=(N_SAMPLES, DIM))).astype(dtype=scalar),
        ),
        truth=cast("EventArray", z_true),
    )

    splits: DatasetSplits = DeconvolveDataset(batch_size=1024, seed=0).splits_from_data(
        data=pops.interleave()
    )
    _check_precision(splits, scalar)
    result: TrainResult = engine_module.train(
        splits,
        dim=DIM,
        hidden_units=64,
        n_layers=2,
        n_epochs=EPOCHS,
        seed=SEED,
    )

    raw: NDArray[np.double] = (
        np.asarray(a=result.g(pops.mc.z)).ravel().astype(dtype=np.double)
    )
    weights: NDArray[np.double] = raw * len(raw) / raw.sum()

    # Score in float64 in both arms: only the unfolding dtype is under test,
    # so the measuring stick has to be the same one for each.
    truth: NDArray[np.double] = pops.truth.astype(dtype=np.double)
    gen: NDArray[np.double] = pops.mc.z.astype(dtype=np.double)
    improvements: list[float] = []
    for i in range(DIM):
        before: float = wasserstein_distance(truth[:, i], gen[:, i])
        after: float = wasserstein_distance(truth[:, i], gen[:, i], v_weights=weights)
        improvements.append(100.0 * (before - after) / before)

    _ = sys.stdout.write(
        f"SUMMARY dtype={DTYPE} seed={SEED} "
        f"mean_improvement={np.mean(improvements):.4f} "
        f"min_improvement={np.min(improvements):.4f} "
        f"val_loss={result.history['val_d'][-1]:.10f} "
        f"epochs={len(result.history['val_d'])}\n"
    )


if __name__ == "__main__":
    main()
