"""The Keras surface the benchmarks use, typed. Import under `TYPE_CHECKING` only.

`keras.Model`'s methods sit behind an untyped decorator, so `compile`, `fit`,
`predict` and `__call__` all read as Unknown. `DeconvolveModel` is deliberately
narrower than this: the package itself never calls `fit` or `predict`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import keras
    import numpy as np
    from deconvolve.coretypes import EventArray
    from jax import Array
    from numpy.typing import NDArray


class KerasModel(Protocol):
    def __call__(self, inputs: NDArray[np.floating], /, *, training: bool) -> Array: ...

    def compile(self, *, optimizer: keras.optimizers.Optimizer, loss: str) -> None: ...

    def fit(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        /,
        *,
        batch_size: int,
        epochs: int,
        shuffle: bool = True,
        verbose: int = 0,
        sample_weight: NDArray[np.floating] | None = None,
        validation_split: float = 0.0,
        validation_data: tuple[NDArray[np.floating], ...] | None = None,
        callbacks: Sequence[keras.callbacks.Callback] = (),
    ) -> keras.callbacks.History: ...

    def predict(
        self, x: NDArray[np.floating], /, *, batch_size: int, verbose: int
    ) -> EventArray: ...
