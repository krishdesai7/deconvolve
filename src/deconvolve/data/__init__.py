"""The dataset, from its sources to the accelerator.

Every source (`jets`, the Gaussian draw in `datasets`, a user's own arrays)
produces `arrays.RawEvents`, in physical units. From there the same events are
described in three forms along the way. `RawEvents.populations` gives
`deconvolve.coretypes.Populations`, the physics form; `Populations.interleave`
turns it into a `ZXY`, the labelled transport form that `datasets` shuffles
and splits; and `device` moves those splits onto the accelerator as the
training form. `config` parses Gaussian dataset configs, and `download`
fetches and caches the jet data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import arrays, config, datasets, device, download, jets, sample
from .arrays import RawEvents, Scale, coerce_events, standardize, standardize_like
from .config import (
    gaussian_config_from_params,
    parse_gaussian_config,
    sigma_to_covariance,
)
from .datasets import ArrayDataset, DeconvolveDataset, split_events
from .device import (
    DEFAULT_EVAL_BATCH_SIZE,
    DeviceSplits,
    EvalSplit,
    TrainSplit,
    gather,
    grouping,
    train_indices,
)
from .download import PID_CHARGE, download_jet_data
from .jets import load_jet_dataset, load_jet_events, missing_jet_caches
from .sample import (
    EVENTS_FILE,
    Sample,
    check_truth,
    gaussian_sample,
    jet_sample,
    load_events,
    load_sample,
    sample_from_events,
    save_events,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Final

__all__: Final[Sequence[str]] = (
    "DEFAULT_EVAL_BATCH_SIZE",
    "EVENTS_FILE",
    "PID_CHARGE",
    "ArrayDataset",
    "DeconvolveDataset",
    "DeviceSplits",
    "EvalSplit",
    "RawEvents",
    "Sample",
    "Scale",
    "TrainSplit",
    "arrays",
    "check_truth",
    "coerce_events",
    "config",
    "datasets",
    "device",
    "download",
    "download_jet_data",
    "gather",
    "gaussian_config_from_params",
    "gaussian_sample",
    "grouping",
    "jet_sample",
    "jets",
    "load_events",
    "load_jet_dataset",
    "load_jet_events",
    "load_sample",
    "missing_jet_caches",
    "parse_gaussian_config",
    "sample",
    "sample_from_events",
    "save_events",
    "sigma_to_covariance",
    "split_events",
    "standardize",
    "standardize_like",
    "train_indices",
)
