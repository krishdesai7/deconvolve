"""A progress bar for a fit, where there is somewhere to draw one."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
)

try:
    from IPython.display import display
except ImportError:  # Only a notebook needs it, and a notebook has it.
    display = None

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from typing import Any, Final

    from rich.progress import TaskID

_SECONDS_BETWEEN_UPDATES: Final = 0.1


def _bar(console: Console, /, *, auto_refresh: bool) -> Progress:
    return Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(elapsed_when_finished=True),
        console=console,
        auto_refresh=auto_refresh,
    )


@contextmanager
def epoch_progress(
    total: int, *, enabled: bool, console: Console | None = None
) -> Generator[Callable[[int], None] | None]:
    """Show a bar, and yield the function to call with the epochs done so far.

    `None`, and no bar, if it is not `enabled` or the output is neither a
    terminal nor a notebook, such as a batch log.
    """
    console = console or Console(stderr=True)
    if not enabled:
        yield None
    elif console.is_jupyter and display is not None:
        yield _notebook_bar(total, console, show=display)
    elif console.is_terminal and not console.is_dumb_terminal:
        with _bar(console, auto_refresh=True) as bar:
            task: TaskID = bar.add_task("Training", total=total)
            yield lambda epoch: bar.update(task, completed=epoch)
    else:
        yield None


def _notebook_bar(
    total: int, console: Console, /, *, show: Callable[..., Any]
) -> Callable[[int], None]:
    """Draw through IPython's own display handle.

    Rich's live display needs `ipywidgets` in a notebook, so the bar is never
    started: it is only rendered again on each update.
    """
    bar: Progress = _bar(console, auto_refresh=False)
    task: TaskID = bar.add_task("Training", total=total)
    handle: Any = show(bar, display_id=True)
    drawn: float = time.monotonic()

    def advance(epoch: int) -> None:
        nonlocal drawn
        bar.update(task, completed=epoch)
        now: float = time.monotonic()
        if epoch >= total or now - drawn >= _SECONDS_BETWEEN_UPDATES:
            drawn = now
            handle.update(bar)

    return advance
