"""The progress bar: a terminal, a notebook, or nothing."""

from __future__ import annotations

import io
import warnings
from typing import TYPE_CHECKING

import pytest
from deconvolve.instrumentation import progress
from deconvolve.instrumentation.progress import epoch_progress
from rich.console import Console

if TYPE_CHECKING:
    from rich.progress import Progress


def test_disabled_is_silent() -> None:
    screen = io.StringIO()
    console = Console(file=screen, force_terminal=True)
    with epoch_progress(3, enabled=False, console=console) as advance:
        assert advance is None
    assert not screen.getvalue()


def test_a_batch_log_is_silent() -> None:
    log = io.StringIO()
    console = Console(file=log, force_terminal=False)
    with epoch_progress(3, enabled=True, console=console) as advance:
        assert advance is None
    assert not log.getvalue()


def test_a_terminal_shows_a_bar() -> None:
    screen = io.StringIO()
    console = Console(file=screen, force_terminal=True, _environ={"TERM": "xterm"})
    with epoch_progress(3, enabled=True, console=console) as advance:
        assert advance is not None
        for epoch in (1, 2, 3):
            advance(epoch)
    assert "3/3" in screen.getvalue()


def test_a_notebook_updates_one_display(monkeypatch: pytest.MonkeyPatch) -> None:
    shown: list[bool] = []
    updates: list[float] = []

    class Handle:
        def update(self, bar: Progress) -> None:
            updates.append(bar.tasks[0].percentage)

    def display(_bar: Progress, *, display_id: bool) -> Handle:
        shown.append(display_id)
        return Handle()

    monkeypatch.setattr(progress, "display", display)
    console = Console(file=io.StringIO(), force_jupyter=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with epoch_progress(500, enabled=True, console=console) as advance:
            assert advance is not None
            for epoch in range(1, 501):
                advance(epoch)
    assert shown == [True]
    assert updates[-1] == pytest.approx(100)
    # Redrawn on a clock, so a fast fit does not flood the notebook.
    assert len(updates) < 100
