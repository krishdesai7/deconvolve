"""How the package behaves towards whoever is running it.

None of these can change a weight or a score.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from typing import Literal


class Settings(NamedTuple):
    """The settings in force; `deconvolve.Config` is the way to change them."""

    progress: bool = True
    log_level: str = "warning"
    latex: bool | Literal["auto"] = "auto"
    timing: bool = True


_current: Settings = Settings()


def current() -> Settings:
    """The settings in force."""
    return _current


def replace_current(settings: Settings, /) -> Settings:
    """Put `settings` in force, and return the ones they replace."""
    global _current
    previous: Settings = _current
    _current = settings
    return previous
