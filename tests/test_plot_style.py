"""The figure style must not leak into the caller's own matplotlib settings."""

from __future__ import annotations

import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from typing import TYPE_CHECKING

import matplotlib as mpl
import pytest
from deconvolve.evaluation import plotting

if TYPE_CHECKING:
    from pathlib import Path


def test_importing_the_package_leaves_the_style_alone() -> None:
    """In a fresh interpreter, since this one has long since imported it.

    The backend is left out: `uncertainty.report` still calls `mpl.use("Agg")`
    at import, which goes when that module is refactored.
    """
    script: str = (
        "import matplotlib as mpl; before = dict(mpl.rcParams)\n"
        "import deconvolve.evaluation, deconvolve.workflows\n"
        "print(sorted(k for k, v in mpl.rcParams.items()"
        " if v != before[k] and not k.startswith('backend')))"
    )
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_drawing_uses_the_style_and_then_restores_the_callers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    during: dict[str, object] = {}

    def capture(*_args: object, **_kwargs: object) -> None:
        during.update(mpl.rcParams)  # ty: ignore[no-matching-overload]

    monkeypatch.setattr(plotting, "save_figure", capture)
    history: dict[str, list[float]] = {
        "train_d": [0.7, 0.69],
        "train_g": [0.7, 0.69],
        "val_d": [0.7, 0.69],
    }
    with mpl.rc_context(rc={"font.size": 7}):
        before: dict[str, object] = dict(mpl.rcParams)
        plotting.plot_losses(history, save_path=tmp_path / "losses.pdf")
        assert dict(mpl.rcParams) == before

    # `pdf.fonttype` is read by the save, so the style must still be on by then.
    # `RcParams` normalises values as matplotlib does (`serif` to `["serif"]`).
    expected: dict[str, object] = dict(mpl.RcParams(plotting._STYLE))
    assert {key: during[key] for key in expected} == expected


def test_the_style_is_restored_when_drawing_fails(tmp_path: Path) -> None:
    before: dict[str, object] = dict(mpl.rcParams)
    with pytest.raises(KeyError):
        plotting.plot_losses({}, save_path=tmp_path / "losses.pdf")
    assert dict(mpl.rcParams) == before
