"""The Python interface: what `import deconvolve` offers.

`unfold` trains on arrays and returns an `Unfolding`; `load` opens a run
directory as one. `Config` changes how the package behaves while it works, and
`Observable` how a figure or report presents a variable. The work itself is done
by the same functions as the command line's, in `deconvolve.workflows`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..coretypes import Observable
from ..instrumentation import Config
from . import datasets
from .plots import Plot
from .unfolding import Baseline, Unfolding, load, unfold

if TYPE_CHECKING:
    from typing import Final

__all__: Final = (
    "Baseline",
    "Config",
    "Observable",
    "Plot",
    "Unfolding",
    "datasets",
    "load",
    "unfold",
)
