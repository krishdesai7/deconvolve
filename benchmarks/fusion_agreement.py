"""Does `train(fused=False)` reproduce `train(fused=True)`, and how closely?

Each objective trains twice per mode from the same seeds. The two repeats of a
mode measure the hardware's own run-to-run noise, and the fused/eager difference
only means something against that. Synthetic events at the jet run's network
size, so there is nothing to download.

```shell
uv run benchmarks/fusion_agreement.py
XLA_FLAGS=--xla_gpu_deterministic_ops=true uv run benchmarks/fusion_agreement.py
```
"""

from __future__ import annotations

import argparse
import os
from typing import TYPE_CHECKING

import deconvolve  # ruff: ignore[unused-import]  -- pins KERAS_BACKEND before keras loads
import jax
import numpy as np
from deconvolve.coretypes import (
    EXTENDED_PRECISION,
    STANDARD_PRECISION,
    ZXY,
    Events,
    Objective,
)
from deconvolve.data import DeconvolveDataset
from deconvolve.training import train
from deconvolve.training.selection import weights_per_epoch

if TYPE_CHECKING:
    from deconvolve.coretypes import DatasetSplits, EventArray
    from deconvolve.training import TrainResult
    from numpy.typing import NDArray

COLUMNS: tuple[str, ...] = ("train_d", "train_g", "val_d", "val_mmd", "val_ess")


def toy_splits(n: int, dim: int) -> DatasetSplits:
    """`n` nature and `n` MC events, shifted apart so `g` has work to do."""
    rng = np.random.default_rng(seed=0)
    z: EventArray = rng.normal(size=(2 * n, dim)).astype(STANDARD_PRECISION)
    z[:n] += 0.2
    x: EventArray = z + rng.normal(scale=0.4, size=z.shape).astype(STANDARD_PRECISION)
    y: NDArray[np.ubyte] = np.repeat(np.array([1, 0], dtype=np.ubyte), n)
    return DeconvolveDataset(batch_size=1024, seed=1).splits_from_data(
        data=ZXY(Events(z, x), y)
    )


def epoch_gaps(a: TrainResult, b: TrainResult, /) -> NDArray[EXTENDED_PRECISION]:
    """Each epoch's largest absolute difference over both networks' parameters."""
    return np.max(
        [
            np.abs(
                np.asarray(p, EXTENDED_PRECISION) - np.asarray(q, EXTENDED_PRECISION)
            )
            .reshape(len(p), -1)
            .max(axis=1)
            for p, q in zip(
                jax.tree.leaves(a.params), jax.tree.leaves(b.params), strict=True
            )
        ],
        axis=0,
    )


def compare(name: str, pair: tuple[TrainResult, TrainResult], z: EventArray, /) -> None:
    """Print where two runs part ways, from raw parameters to the selected `g`."""
    a, b = pair
    gaps = epoch_gaps(a, b)
    differing = np.flatnonzero(gaps)
    first = f"epoch {differing[0] + 1}" if differing.size else "never"
    print(f"  {name}")
    print(
        f"    params    first differ: {first:<10} max |diff| "
        f"first epoch {gaps[0]:.2e}, last epoch {gaps[-1]:.2e}"
    )
    for key in COLUMNS:
        p, q = (np.asarray(r.history[key], EXTENDED_PRECISION) for r in (a, b))
        print(
            f"    {key:<9} {int(np.count_nonzero(p != q)):>3}/{len(p)} epochs differ, "
            f"max |diff| {np.abs(p - q).max():.2e}, "
            f"max relative {np.max(np.abs(p - q) / np.abs(q)):.2e}"
        )
    w, v = (
        np.asarray(
            weights_per_epoch(r.g, r.params, z)[r.best_epoch], EXTENDED_PRECISION
        )
        for r in (a, b)
    )
    print(
        f"    selected  epoch {a.best_epoch + 1} vs {b.best_epoch + 1}, "
        f"test MMD^2 {a.mmd_test!r} vs {b.mmd_test!r}, "
        f"weights RMS diff {np.sqrt(np.mean((w - v) ** 2)):.2e} "
        f"(spread {v.std():.2e})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    _ = parser.add_argument("--n-samples", type=int, default=200_000)
    _ = parser.add_argument("--dim", type=int, default=12)
    _ = parser.add_argument("--n-epochs", type=int, default=30)
    args = parser.parse_args()

    print(f"device     {jax.devices()[0]!r} ({jax.default_backend()})")
    print(f"jax        {jax.__version__}")
    print(f"XLA_FLAGS  {os.environ.get('XLA_FLAGS', '<unset>')}")
    print(
        f"setup      n={args.n_samples} per class, dim={args.dim}, "
        f"{args.n_epochs} epochs"
    )

    splits = toy_splits(args.n_samples, args.dim)
    z = splits.test.as_arrays().partition().mc.z

    def run(objective: Objective, *, fused: bool) -> TrainResult:
        return train(
            splits,
            dim=args.dim,
            hidden_units=128,
            n_layers=3,
            seed=3,
            n_epochs=args.n_epochs,
            log_every=args.n_epochs,
            objective=objective,
            fused=fused,
        )

    for objective in Objective:
        fused = run(objective, fused=True), run(objective, fused=True)
        eager = run(objective, fused=False), run(objective, fused=False)
        print(f"\n{objective.value}")
        compare("fused vs fused (noise)", fused, z)
        compare("eager vs eager (noise)", eager, z)
        compare("fused vs eager", (fused[0], eager[0]), z)


if __name__ == "__main__":
    main()
