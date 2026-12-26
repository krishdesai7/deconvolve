"""Layered configuration: discovery and merge (`layers`), the command tree it validates
against (`spec`), and `deconvolve config show` rendering (`show`).

Only `layers` is re-exported. Importing config is stdlib-only; `spec` requires Typer and
`show` imports Rich, and are imported by path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .layers import (
    ConfigError,
    Layer,
    Resolved,
    default_map,
    discover,
    load,
    origins_for,
)

if TYPE_CHECKING:
    from typing import Final

__all__: Final = (
    "ConfigError",
    "Layer",
    "Resolved",
    "default_map",
    "discover",
    "load",
    "origins_for",
)
