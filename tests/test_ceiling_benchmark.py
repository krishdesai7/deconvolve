"""`ceiling.py` must score on the same scale as a run's `val_d`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from deconvolve.coretypes import STANDARD_PRECISION
from deconvolve.training import weighted_bce

from benchmarks.ceiling import _class_balance


def test_the_balanced_keras_reduction_is_the_training_loss() -> None:
    rng = np.random.default_rng(seed=0)
    y = np.repeat(np.array([1, 0], dtype=STANDARD_PRECISION), [100, 500])
    d = rng.uniform(low=0.05, high=0.95, size=600).astype(STANDARD_PRECISION)
    w = np.ones_like(y)
    w[100:] = rng.uniform(low=0.5, high=1.5, size=500)
    w[100:] /= w[100:].mean()

    # Keras divides a weighted loss by the row count, not by the weight sum.
    row = -(y * np.log(d) + (1 - y) * np.log(1 - d))
    keras_like = float(np.mean(_class_balance(y) * w * row))

    ours = float(weighted_bce(*(jnp.asarray(a) for a in (d, y, w, np.ones_like(y)))))
    np.testing.assert_allclose(keras_like, ours, rtol=1e-4)


def test_equal_classes_are_left_alone() -> None:
    y = np.repeat(np.array([1, 0], dtype=STANDARD_PRECISION), 50)
    np.testing.assert_allclose(_class_balance(y), 1.0)
