"""Deconvolve: Reweighting Adversarial Networks (RANs) for unfolding.

A library for training and evaluating reweighting adversarial networks.

Importing anything under `deconvolve` first pins the Keras 3 backend to JAX
and matches the 64-bit modes of both to `STANDARD_PRECISION`. Keras reads its settings
once, when it is first imported, so they must be in place before any submodule
imports it. A value already in the environment always wins.

The package runs at one precision end to end, float32 as shipped. The pin is
`STANDARD_PRECISION` in `deconvolve.coretypes.constants`; `EventArray`, the layer
dtypes in `deconvolve.training.models` and the 64-bit modes set here all follow
from it. Host arithmetic that needs more, such as scores and the variance
decomposition, uses `EXTENDED_PRECISION` from the same module.

Import the submodule needed (`from deconvolve.workflows import run`); the CLI
re-exports below are the sole exception.

Only `cli.py` sits beside `__init__.py` and `__main__.py`; everything else
lives in a subpackage: `config` (layered CLI configuration: discovery and
merge, the command spec, `config show`), and by pipeline stage `data`,
`training` (models, the fused loop, MMD), `evaluation` (metrics and plots),
`baselines`, `uncertainty`, `workflows` (the orchestration behind
`deconvolve train` and `deconvolve leakage-check`), `reporting` (the LaTeX
dossier and its template) and `instrumentation` (timing and logging setup).
"""

# ruff: file-ignore[module-import-not-at-top-of-file] -- the pin configures jax and
# keras, so it has to be read before anything else here is imported

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import jax
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Final

os.environ.setdefault(key="KERAS_BACKEND", value="jax")  # pyrefly: ignore[unused-call-result]

from .coretypes import STANDARD_PRECISION

# Left off, a 64-bit pin would not fail: JAX and Keras would each truncate the
# run to float32 without raising. `jax.config` rather than the environment,
# because `coretypes` has already imported jax by the time the pin is known.
_WIDE: Final[bool] = np.finfo(STANDARD_PRECISION).bits > 32
if "JAX_ENABLE_X64" not in os.environ:
    jax.config.update("jax_enable_x64", _WIDE)
if _WIDE:
    os.environ.setdefault(key="KERAS_X64_MODE", value="explicit_x64")  # pyrefly: ignore[unused-call-result]

from . import cli
from .cli import (
    app,
    configure,
    evaluate_command,
    ibu_command,
    leakage_check_command,
    train_command,
)

__all__: Final[Sequence[str]] = (
    "app",
    "cli",
    "configure",
    "evaluate_command",
    "ibu_command",
    "leakage_check_command",
    "train_command",
)
