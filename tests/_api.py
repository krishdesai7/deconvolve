"""Small samples in a user's own units, for tests of the Python API."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import Any

    from numpy.typing import NDArray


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
