from __future__ import annotations

from typing import TYPE_CHECKING

from . import logging_config, progress, settings, timing
from .logging_config import configure_logging
from .progress import epoch_progress
from .settings import Config, session
from .timing import (
    SHARED_PHASES,
    SHARED_TIMINGS_FILE,
    TIMING_ENV_VAR,
    Phase,
    Recorder,
    enable,
    is_enabled,
    note,
    phase,
    phases,
    record,
    report,
    reset,
    write,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Final

__all__: Final[Sequence[str]] = (
    "SHARED_PHASES",
    "SHARED_TIMINGS_FILE",
    "TIMING_ENV_VAR",
    "Config",
    "Phase",
    "Recorder",
    "configure_logging",
    "enable",
    "epoch_progress",
    "is_enabled",
    "logging_config",
    "note",
    "phase",
    "phases",
    "progress",
    "record",
    "report",
    "reset",
    "session",
    "settings",
    "timing",
    "write",
)
