"""Small samples in a user's own units, for tests of the Python API."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from deconvolve.coretypes import CACHE_FILENAMES, STANDARD_PRECISION

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from deconvolve.coretypes import EventArray
    from numpy.typing import NDArray


SMALL: dict[str, Any] = {
    "n_epochs": 2,
    "hidden_units": 4,
    "n_layers": 1,
    "batch_size": 64,
    "n_disc_steps": 2,
    "seed": 1,
}
"""Settings for a fit that takes a second and learns nothing much."""


def toy_arrays(
    n_nature: int = 600, n_mc: int = 900, dim: int = 2, seed: int = 0
) -> dict[str, Any]:
    """Unit-width Gaussians around 50, smeared by 0.5, keyed as `unfold` takes them."""
    rng: np.random.Generator = np.random.default_rng(seed)
    z_gen: NDArray[np.double] = rng.normal(50.0, 1.0, size=(n_mc, dim))
    z_truth: NDArray[np.double] = rng.normal(50.3, 1.0, size=(n_nature, dim))
    return {
        "z_gen": z_gen,
        "x_sim": z_gen + rng.normal(0.0, 0.5, size=z_gen.shape),
        "x_data": z_truth + rng.normal(0.0, 0.5, size=z_truth.shape),
        "z_truth": z_truth,
    }


def write_jet_cache(cache_dir: Path, n: int, /) -> Path:
    """A synthetic stand-in for the Zenodo cache, one file per observable."""
    rng: np.random.Generator = np.random.default_rng(1)
    for i, filename in enumerate(CACHE_FILENAMES.values()):
        z_gen: NDArray[np.double] = rng.gamma(3.0 + i, 2.0, n)
        z_true: NDArray[np.double] = rng.gamma(3.3 + i, 2.0, n)
        np.savez(
            cache_dir / f"{filename}.npz",
            z_gen=z_gen,
            x_sim=z_gen + rng.normal(size=n),
            z_true=z_true,
            x_data=z_true + rng.normal(size=n),
        )
    return cache_dir


def stub_omnifold(**kwargs: Any) -> EventArray:
    """Stand in for the TensorFlow worker."""
    return np.ones(len(kwargs["z_target"]), dtype=STANDARD_PRECISION)
