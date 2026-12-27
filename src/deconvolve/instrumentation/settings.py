"""How the package behaves towards whoever is running it.

None of these can change a weight or a score.
"""

from __future__ import annotations

import logging
from contextlib import ContextDecorator, contextmanager
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

from .logging_config import APP_LOGGER, FONT_SUBSETTER
from .timing import isolated

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from logging import Logger
    from typing import Literal

    from .timing import Recorder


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


def _level_name(value: str | int, /) -> str:
    """A logging level's name, given that or the number `logging` has for it."""
    for name, number in logging.getLevelNamesMapping().items():
        if value == number or (isinstance(value, str) and value.upper() == name):
            return name.lower()
    raise ValueError(f"log_level must be a logging level, not {value!r}")


def _changed(
    settings: Settings,
    /,
    *,
    progress: bool | None,
    log_level: str | int | None,
    latex: bool | Literal["auto"] | None,
    timing: bool | None,
) -> Settings:
    """`settings` with the options that are not `None` replaced."""
    if latex is not None and latex not in {True, False, "auto"}:
        raise ValueError(f"latex must be True, False or 'auto', not {latex!r}")
    return Settings(
        progress=settings.progress if progress is None else progress,
        log_level=settings.log_level if log_level is None else _level_name(log_level),
        latex=settings.latex if latex is None else latex,
        timing=settings.timing if timing is None else timing,
    )


class Config(ContextDecorator):
    """Settings for a block or a function; `Config.set` changes them for good.

    ```python
    dcv.Config.set(progress=False)  # from here on
    with dcv.Config(latex=False):  # inside the block
        result.plot("losses")


    @dcv.Config(progress=False)  # inside the function
    def scan(): ...
    ```

    Only the options given are changed, and leaving the block puts back what it
    found. None of them can change a weight or a score.

    Args:
        progress: Show a progress bar while training, in a terminal or notebook.
        log_level: The level of the `deconvolve` logger, and no other: a name
            such as `"info"`, or `logging.INFO`.
        latex: Whether figures are typeset with LaTeX. `"auto"` uses it if it
            is installed.
        timing: Record how long each phase takes, for `save` to write.

    Raises:
        ValueError: An option has a value it cannot have.
    """

    def __init__(
        self,
        *,
        progress: bool | None = None,
        log_level: str | int | None = None,
        latex: bool | Literal["auto"] | None = None,
        timing: bool | None = None,
    ) -> None:
        self._change: Callable[[Settings], Settings] = partial(
            _changed,
            progress=progress,
            log_level=log_level,
            latex=latex,
            timing=timing,
        )
        # Now, so that a bad option is reported where it was written.
        _ = self._change(current())
        # A stack, since a decorated function can call itself.
        self._found: list[Settings] = []

    @classmethod
    def set(
        cls,
        *,
        progress: bool | None = None,
        log_level: str | int | None = None,
        latex: bool | Literal["auto"] | None = None,
        timing: bool | None = None,
    ) -> None:
        """Change the settings from here on."""
        _ = replace_current(
            _changed(
                current(),
                progress=progress,
                log_level=log_level,
                latex=latex,
                timing=timing,
            )
        )

    def __enter__(self) -> None:
        self._found.append(replace_current(self._change(current())))

    def __exit__(self, *_exc: object) -> None:
        _ = replace_current(self._found.pop())


@contextmanager
def _logging_at(level: str, /) -> Generator[None]:
    """Hold the package's logger at `level`, and the font subsetter's quiet.

    A handler is added only where there is none at all, so that a script or
    notebook which never set logging up still sees the messages. The root logger
    is the caller's own, and is left alone.
    """
    app: Logger = logging.getLogger(APP_LOGGER)
    fonts: Logger = logging.getLogger(FONT_SUBSETTER)
    levels: tuple[int, int] = (app.level, fonts.level)
    handler: logging.Handler | None = None
    if not app.hasHandlers():
        handler = logging.StreamHandler()
        app.addHandler(handler)
    app.setLevel(level.upper())
    fonts.setLevel(logging.ERROR)
    try:
        yield
    finally:
        app.setLevel(levels[0])
        fonts.setLevel(levels[1])
        if handler is not None:
            app.removeHandler(handler)


@contextmanager
def session(recorder: Recorder | None = None, /) -> Generator[Recorder | None]:
    """What every call of the Python interface runs inside.

    Applies the settings in force and undoes them on the way out. Phases are
    recorded into `recorder`, or a new one, which is yielded; `None` if timing is
    off.
    """
    settings: Settings = current()
    with (
        _logging_at(settings.log_level),
        isolated(settings.timing, recorder) as recording,
    ):
        yield recording
