"""Fixed values shared across the package.

The Zenodo jet dataset, its cache layout, plot metadata, the default purity threshold,
and the sentinel for an absent particle level.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .enums import Objective
from .observables import Observable

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Final


# The module's standard floating type. A bare assignment with neither a `type` keyword
# nor a type annotation is a type alias as well as a value.
STD_PREC = np.single

# The wider type, for host arithmetic that requires greater precision.
# A bare assignment for the same reason as `STD_PREC`.
EXT_PREC = np.double

# Fixed by the isolated OmniFold worker's NPZ format, independent of event dtype.
OMNIFOLD_TIMING_DTYPE = np.single

"""The dispersion penalty's tuned coefficient for each objective. Wasserstein at 0.015
scores ~4 points below BCE, and BCE at 0.5 barely reweights at all. See "The Wasserstein
objective" in `benchmarks/README.md`.
"""
DEFAULT_LAMBDA_DISPERSION: Final = {
    Objective.bce: 0.015,
    Objective.wasserstein: 0.5,
}

"""The Wasserstein critic's gradient penalty coefficient. 0.1, 1 and 10 agree at
particle level within 1 SE. See "The Wasserstein objective" in `benchmarks/README.md`.
"""
LAMBDA_GP: Final = 10.0

"""Generated Gaussian datasets, the per-variable jet caches pulled from Zenodo, and the
XLA compilation cache under `jax/`. It is `.cache` unless `DECONVOLVE_CACHE_DIR` is set,
relocating the tree to e.g. `$SCRATCH`. `~` is expanded, and an empty value falls back
to the default rather than being taken as `cwd`.
"""
CACHE_ENV_VAR: Final = "DECONVOLVE_CACHE_DIR"
CACHE_DIR: Final = Path(os.environ.get(key=CACHE_ENV_VAR) or ".cache").expanduser()


# XLA keys its persistent cache on lowered HLO plus the jaxlib and backend versions, so
# a stale entry is just a cache miss. Upgrading JAX/changing architecture only costs a
# recompile. It is unbounded by default (`jax_compilation_cache_max_size` is -1), but a
# run adds at most a few MB and only for a shape/config it has not seen, so it plateaus.
COMPILE_CACHE_DIR: Final = CACHE_DIR / "jax"

# Every distance metric is *displayed* multiplied by this and *stored* unscaled.
# `metrics.json` is a machine interface, so it holds the divergences as defined
METRIC_DISPLAY_SCALE: Final = 1e3

# Sliced Wasserstein distance scores every observable at once, so it has no variable to
# be keyed by. It holds one record per level, `{"detector": ..., "particle":
# ...}`, and anything iterating the per-variable entries skips it by this name.
JOINT_METRICS_KEY: Final = "joint"

# Checkpoints, arrays, figures, the metrics and timing JSON is stored one level down.
ARTIFACTS_DIR: Final = "artifacts"


def artifacts_dir(run_dir: Path, /) -> Path:
    """The run's supporting-material subdirectory, created on demand."""
    path: Path = run_dir / ARTIFACTS_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


ZENODO_RECORD: Final = 3548091
GENERATORS: Final = ("Pythia26", "Herwig")
N_FILES: Final = 17

SUBSTRUCTURE_VARIABLES: Final = (
    "m",
    "M",
    "w",
    "tau21",
    "zg",
    "sdm",
    # Beyond the OmniFold six. `-v` selects any subset, so the six are reachable as
    # `-vm -vM -vw -vtau21 -vzg -vsdm`.
    "q",
    "f_ch",
    "lha",
    "ang2",
    "ptd",
    "n_ch",
)

# Cache-safe filenames: avoid case collisions on case-insensitive filesystems
# (macOS APFS default), where "m.npz" and "M.npz" resolve to the same path.
CACHE_FILENAMES: Final = {
    "m": "mass",
    "M": "mult",
    "w": "w",
    "tau21": "tau21",
    "zg": "zg",
    "sdm": "sdm",
    "q": "q",
    "f_ch": "f_ch",
    "lha": "lha",
    "ang2": "ang2",
    "ptd": "ptd",
    "n_ch": "n_ch",
}


def _jet(*, xlim: tuple[float, float], title: str, symbol: str) -> Observable:
    return Observable(title=title, symbol=symbol, xlim=xlim, bins=20)


r"""The value `_get_var` writes for a jet groomed to nothing.

Soft drop grooms some jets down to a single prong, leaving $m_{sd} = 0$ and $\ln(\rho) =
 \ln\left(\frac{m_{sd}^2}{p_T^2}\right) = -\infty$. Those jets take this value instead.
 Unlike $-\infty$ (or $10^{-100}$ added inside the log by the OmniFold observable, which
 floors at $-230$) it does not swamp the mean and variance that standardise the features

It is **not** a bound on the observable: real jets reach -37.9, so this sentinel sits
 inside the distribution rather than below it, and ~0.75% of events fall past it.
 `SDM_XLIM` is an axis limit chosen for the bulk, not derived from the sentinel.

The degenerate jets are a spike superimposed on a smooth tail, and the fraction is
 generator-dependent (detector level: Herwig 0.034%, Pythia 0.057%) -- exactly the shape
 `benchmarks/response.py` is built to detect. But the most information an "is it at the
 floor?" bit can carry at those rates is 1.5e-5 nats, against a measured $I(S; X | Z)$
 of 3.6e-3 nats, i.e. 0.42% of the effect. Moving the sentinel would shift the
 standardisation statistics for a correction two orders of magnitude smaller.

The spike is never ambiguous, either: reaching exactly -14.0 from a continuous log is
 measure-zero, so an event at the sentinel is a degenerate jet and nothing else.
"""
LOG_RHO_FLOOR: Final = -14.0

# Covers ~99.25% of events. The remainder is a genuine tail, not an artifact.
SDM_XLIM: Final = (-14.0, -2.0)
JET_OBS: Final[Mapping[str, Observable]] = {
    "m": _jet(xlim=(0, 75), title="Jet Mass", symbol=r"$m$ [GeV]"),
    "M": _jet(xlim=(0, 80), title="Jet Constituent Multiplicity", symbol=r"$M$"),
    "w": _jet(xlim=(0, 0.6), title="Jet Width", symbol=r"$w$"),
    "tau21": _jet(
        xlim=(0, 1.2),
        title=r"$N$-subjettiness Ratio",
        symbol=r"$\tau_{21}^{(\beta=1)}$",
    ),
    "zg": _jet(xlim=(0, 0.5), title="Groomed Jet Momentum Fraction", symbol=r"$z_g$"),
    "sdm": _jet(xlim=SDM_XLIM, title="Soft Drop Jet Mass", symbol=r"$\ln\rho$"),
    "q": _jet(xlim=(-0.5, 0.5), title="Jet Charge", symbol=r"$q$"),
    "f_ch": _jet(xlim=(0, 1), title="Jet Charge Fraction", symbol=r"$f_{ch}$"),
    "lha": _jet(
        xlim=(0, 0.8), title="Les Houches Angularity", symbol=r"$\lambda^{1}_{0.5}$"
    ),
    "ang2": _jet(xlim=(0, 0.3), title="Jet Angularity", symbol=r"$\lambda^{1}_{2}$"),
    "ptd": _jet(
        xlim=(0.1, 1), title="Transverse Momentum Dispersion", symbol=r"$p_T^D$"
    ),
    "n_ch": _jet(
        xlim=(0, 50), title="Charged Constituent Multiplicity", symbol=r"$n_{ch}$"
    ),
}

# How the observables are *presented*. Applied at render time only.
#
# m -> ln ρ -> λ^1_0.5 -> w -> λ^1_2 -> z_g -> τ_21 -> M -> n_ch -> f_ch -> p_T^D -> q
#
# `M` next to `n_ch` exposes the baseline hadronization ratio (n_ch / M ~ 2/3, from pion
# isospin); `f_ch` bridges particle counting and track-based energy reconstruction;
# `p_T^D` completes the quark/gluon discriminant system with `M` and `n_ch`; `q` closes
# as the valence flavour indicator.
JET_DISPLAY_ORDER: Final = (
    "m",
    "sdm",
    "lha",
    "w",
    "ang2",
    "zg",
    "tau21",
    "M",
    "n_ch",
    "f_ch",
    "ptd",
    "q",
)

JET_VARIABLE_GROUPS: Final = (
    ("Mass and hard scale (IRC-safe kinematics)", ("m", "sdm")),
    ("Continuous angularities (IRC-safe jet shapes)", ("lha", "w", "ang2")),
    ("Splitting and 2-prong substructure", ("zg", "tau21")),
    (
        "Hadronization, multiplicity and fragmentation (IRC-unsafe)",
        ("M", "n_ch", "f_ch", "ptd", "q"),
    ),
)


# The level figures' page layout.
#
# A panel's width on the rendered page is `linewidth / PANEL_COLUMNS` regardless of the
# figure's own inch size, because `\includegraphics` scales the whole figure by exactly
# as much as widening it grew the figure. The column count alone sets panel width. The
# figure's *absolute* inches, unaffected by that scaling, instead sets the rendered text
# size: `font.size * linewidth_pt / (72 * figure_width_in)`. `PANEL_COLUMNS` sizes the
# panels and `PANEL_WIDTH_INCHES` sizes their labels, independently.
#
# Aspect ratio roughly 5:4. At 3 columns against a 749.4pt landscape text block,
# `PANEL_WIDTH_INCHES = 7.0` renders the 18pt base font at 8.9pt, a normal figure text
# size in print; paired with `_LevelStyle.height_per_dim = 6.6`, a page of six spans 83%
# of the block's height. `PANELS_PER_PAGE = 6` (3x2) keeps panels 5:4-ish without either
# shrinking them (2x2, more pages) or splitting twelve observables awkwardly (3x3 + 3).
#
# `report.py` needs the same numbers to know how many `\includegraphics` pages to emit.
PANEL_COLUMNS: Final = 3
PANELS_PER_PAGE: Final = 6
PANEL_WIDTH_INCHES: Final = 7.0


def figure_pages(dim: int, /) -> int:
    """How many pages a level figure spans for `dim` observables."""
    return max(1, math.ceil(dim / PANELS_PER_PAGE))


def display_order(variables: Sequence[str], /) -> tuple[int, ...]:
    """Indices into `variables`, reordered for presentation.

    Filters `JET_DISPLAY_ORDER` to what this run actually holds, so a `-v` subset stays
    in physics order. Non-jet runs (`dim_0`, `dim_1`, ...) are not in the table and fall
    through to the identity.
    """
    position: dict[str, int] = {name: i for i, name in enumerate(iterable=variables)}
    ordered: tuple[int, ...] = tuple(
        position[name] for name in JET_DISPLAY_ORDER if name in position
    )
    return ordered if len(ordered) == len(variables) else tuple(range(len(variables)))


DEFAULT_PURITY_THRESHOLD: Final = np.sqrt(0.5, dtype=STD_PREC)

"""Stands in for a particle-level value that does not exist for a real measurement,
 which has data but no answer key.

It has to be finite. `normalize_weights` annihilates the nature rows of the generator's
 output by multiplying by $(1 - y) = 0$, and under IEEE 754 that annihilates any finite
 number but not a NaN. `0 * np.nan` is `np.nan`, which then spreads through the class-
 normalizing sum to every weight in the batch, and through `jax.grad` to every gradient.

$-2^{15}$ is that number: absurd on sight for any standardized observable,
exact in every IEEE binary format down to float16, and far enough inside
float16's range (65504) that it survives a narrowing cast instead of becoming
`±inf`, which would put `0 * inf = nan` right back.
"""
TRUTH_SENTINEL: Final = STD_PREC(np.iinfo(int_type=np.short).min)

# The value `deconvolve leakage-check --poison` overwrites z_true with. Any
# far-off-manifold value distinct from TRUTH_SENTINEL works.
POISON_SENTINEL: Final = STD_PREC(-999.0)

LOG2: Final = np.log(2.0, dtype=STD_PREC)
