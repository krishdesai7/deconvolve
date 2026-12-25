"""Gaussian dataset configuration.

Configuration files for Gaussian datasets are YAML files with the following
structure:

```yaml
mu_gen: float | list[float]
mu_true: float | list[float]
sigma_gen: float | list[float] | list[list[float]]
sigma_true: float | list[float] | list[list[float]]
sigma_detector: float | list[float] | list[list[float]]
```
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import yaml

from ..coretypes import EXTENDED_PRECISION, REQUIRED_KEYS, GaussianParams
from ..coretypes.configs import validate_covariance

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from numpy.typing import ArrayLike, NDArray


def _check_dim(dim: int, /) -> None:
    """A covariance is square and non-degenerate, so there is no 0-dimensional one.

    numpy will not catch this on its own: `np.identity(-1)` raises, but
    `np.identity(0)` and `np.diag([])` both hand back a legal `(0, 0)` array.
    Negative is a numpy error; degenerate is only a physics one.
    """
    if dim < 1:
        raise ValueError(f"dim must be at least 1, got {dim}")


def _scalar_covariance(
    arr: NDArray[EXTENDED_PRECISION], dim: int
) -> NDArray[EXTENDED_PRECISION]:
    """Cov = σ²·I  from a single sigma, however it is spelled.

    `0.5`, `[0.5]` and `[[0.5]]` are the same single sigma, so all three land
    here and all three are squared. Dispatching on `size` rather than `ndim`
    catches the last one too.
    """
    val: EXTENDED_PRECISION = arr.ravel()[0]
    if val <= 0:
        raise ValueError(f"sigma scalar must be positive, got {val}")
    return val**2 * np.identity(n=dim, dtype=EXTENDED_PRECISION)


def _diagonal_covariance(
    arr: NDArray[EXTENDED_PRECISION], dim: int
) -> NDArray[EXTENDED_PRECISION]:
    """Cov = diag(σ²) from a per-dimension σ vector."""
    if arr.shape[0] != dim:
        raise ValueError(f"sigma vector has length {arr.shape[0]}, expected {dim = }")
    if np.any(a=arr <= 0):
        raise ValueError("sigma vector elements must be positive")
    return np.diag(v=arr**2).astype(EXTENDED_PRECISION)


def sigma_to_covariance(
    sigma: ArrayLike,
    dim: int,
    /,
) -> NDArray[EXTENDED_PRECISION]:
    """Promote a sigma in any of its three spellings to a covariance matrix.

    A single element is one sigma at any nesting depth (`σ²·I`), a 1-D array of
    `dim` of them is per-dimension (`diag(σ²)`), and a `dim x dim` array is an
    already-formed covariance. An empty sigma needs no branch of its own: it is
    caught by the length check on the vector branch, or the shape check on the
    matrix branch, once `dim` is known to be at least 1.
    """
    _check_dim(dim)
    arr: NDArray[EXTENDED_PRECISION] = np.asarray(a=sigma, dtype=EXTENDED_PRECISION)
    if arr.size == 1:
        return _scalar_covariance(arr, dim)
    if arr.ndim == 1:
        return _diagonal_covariance(arr, dim)
    if arr.ndim == 2:
        validate_covariance(arr, dim, "sigma matrix")
        return arr
    raise ValueError(
        f"sigma must be a single scalar, 1D vector, or 2D matrix, got {arr.ndim = }"
    )


def parse_gaussian_config(config_path: Path) -> GaussianParams:
    """Parse a Gaussian YAML config file, promoting each sigma to a covariance."""
    with config_path.open(encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(stream=f)

    missing: frozenset[str] = REQUIRED_KEYS.difference(raw.keys())
    if missing:
        raise ValueError(f"Config missing required keys: {set(missing)}")

    mu_gen: NDArray[EXTENDED_PRECISION] = np.asarray(
        a=raw["mu_gen"], dtype=EXTENDED_PRECISION
    ).ravel()
    mu_true: NDArray[EXTENDED_PRECISION] = np.asarray(
        a=raw["mu_true"], dtype=EXTENDED_PRECISION
    ).ravel()

    dim: int = mu_gen.shape[0]
    if mu_true.shape[0] != dim:
        raise ValueError(f"mu_true has dim {mu_true.shape[0]}, mu_gen has {dim=}")

    cov_gen: NDArray[EXTENDED_PRECISION] = sigma_to_covariance(raw["sigma_gen"], dim)
    cov_true: NDArray[EXTENDED_PRECISION] = sigma_to_covariance(raw["sigma_true"], dim)
    cov_detector: NDArray[EXTENDED_PRECISION] = sigma_to_covariance(
        raw["sigma_detector"], dim
    )

    return GaussianParams(
        dim=dim,
        mu_gen=mu_gen,
        mu_true=mu_true,
        cov_gen=cov_gen,
        cov_true=cov_true,
        cov_detector=cov_detector,
    )
