from __future__ import annotations

from typing import TYPE_CHECKING

from . import engine, mmd, models, objectives, selection, state, steps
from .engine import train
from .mmd import (
    MMDCache,
    bandwidths,
    build_cache,
    median_bandwidth,
    mmd_curve,
    squared_distances,
    subsample_indices,
    weighted_mmd,
)
from .models import build_discriminator, build_generator
from .objectives import (
    EPS,
    bce_from_sums,
    bce_sums,
    critic_gap_from_sums,
    critic_sums,
    gradient_penalty,
    normalize_weights,
    weight_dispersion,
    weighted_bce,
)
from .selection import MMD_SUBSAMPLE
from .state import (
    PARAMS_FILE,
    EpochParams,
    RunCarry,
    TrainResult,
    TrainState,
    load_params,
    save_params,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Final

__all__: Final[Sequence[str]] = (
    "EPS",
    "MMD_SUBSAMPLE",
    "PARAMS_FILE",
    "EpochParams",
    "MMDCache",
    "RunCarry",
    "TrainResult",
    "TrainState",
    "bandwidths",
    "bce_from_sums",
    "bce_sums",
    "build_cache",
    "build_discriminator",
    "build_generator",
    "critic_gap_from_sums",
    "critic_sums",
    "engine",
    "gradient_penalty",
    "load_params",
    "median_bandwidth",
    "mmd",
    "mmd_curve",
    "models",
    "normalize_weights",
    "objectives",
    "save_params",
    "selection",
    "squared_distances",
    "state",
    "steps",
    "subsample_indices",
    "train",
    "weight_dispersion",
    "weighted_bce",
    "weighted_mmd",
)
