"""Comparison baselines for Deconvolve: IBU and OmniFold.

```python
from deconvolve.baselines import ibu_evaluate_runs, omnifold_evaluate_runs
```

IBU runs in this process. OmniFold cannot: it needs TensorFlow, which cannot
share a Keras backend with JAX. `omnifold_host` is the host half and
`_omnifold_worker.py` -- a PEP 723 script, never imported -- is the other, with
one `.npz` file between them. `notes/agent/omnifold.md` carries the
whole argument, including TensorFlow's silent CPU fallback and how the worker's
environment avoids it.

Both rebuild the run's populations through `_shared` and are scored by the metrics
in `deconvolve.evaluation.metrics`, as Deconvolve is, so a comparison is a
comparison of unfolding methods and nothing else.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import ibu, omnifold_host
from .ibu import (
    VariableUnfolding,
    fit_ibu,
    ibu_metrics,
    read_ibu,
    unfold_variable,
    write_ibu,
)
from .ibu import evaluate_runs as ibu_evaluate_runs
from .ibu import evaluate_single as ibu_evaluate_single
from .omnifold_host import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_N_EPOCHS,
    DEFAULT_N_ITERATIONS,
    WORKER_TIMEOUT_SECONDS,
    OmniFoldResult,
    fit_omnifold,
    read_omnifold,
    worker_script,
    write_omnifold,
)
from .omnifold_host import evaluate_runs as omnifold_evaluate_runs
from .omnifold_host import evaluate_single as omnifold_evaluate_single
from .omnifold_host import unfold as omnifold_unfold

if TYPE_CHECKING:
    from typing import Final

__all__: Final = (
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_N_EPOCHS",
    "DEFAULT_N_ITERATIONS",
    "WORKER_TIMEOUT_SECONDS",
    "OmniFoldResult",
    "VariableUnfolding",
    "fit_ibu",
    "fit_omnifold",
    "ibu",
    "ibu_evaluate_runs",
    "ibu_evaluate_single",
    "ibu_metrics",
    "omnifold_evaluate_runs",
    "omnifold_evaluate_single",
    "omnifold_host",
    "omnifold_unfold",
    "read_ibu",
    "read_omnifold",
    "unfold_variable",
    "worker_script",
    "write_ibu",
    "write_omnifold",
)
