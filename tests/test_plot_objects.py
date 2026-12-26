"""Figures as objects: how they display, save, and do without LaTeX."""

from __future__ import annotations

import contextlib
import io
import shutil
from typing import TYPE_CHECKING

import matplotlib as mpl
import numpy as np
import pytest
from deconvolve.api.plots import Plot
from deconvolve.coretypes import STANDARD_PRECISION, DatasetName, Split
from deconvolve.data import coerce_events, sample_from_events
from deconvolve.evaluation import plotting
from deconvolve.instrumentation import settings
from deconvolve.workflows.train import var_info
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.text import Text

from tests._api import toy_arrays

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

HISTORY: dict[str, list[float]] = {
    "train_d": [0.7, 0.69],
    "train_g": [0.7, 0.69],
    "val_d": [0.7, 0.69],
}

needs_tex = pytest.mark.skipif(
    shutil.which("latex") is None or shutil.which("dvipng") is None,
    reason="needs latex and dvipng",
)


@pytest.fixture(autouse=True)
def _restore_settings() -> Iterator[None]:
    before = settings.current()
    yield
    _ = settings.replace_current(before)


def _without(monkeypatch: pytest.MonkeyPatch, *missing: str) -> None:
    """Hide some programs, and pretend the rest of TeX is installed."""

    def which(name: str) -> str | None:
        return None if name in missing else f"/tex/{name}"

    monkeypatch.setattr(plotting.shutil, "which", which)


def _level() -> list[Figure]:
    raw, names = coerce_events(
        **toy_arrays(n_nature=80, n_mc=80), variables=("jet_mass", "cost_$")
    )
    sample = sample_from_events(
        raw, names, batch_size=4, data_seed=0, dataset=DatasetName.arrays
    )
    test = sample.splits.select(Split.TEST).partition()
    return plotting.level_figures(
        test,
        np.ones(len(test.mc), dtype=STANDARD_PRECISION),
        "detector",
        var_info=var_info(sample),
    )


def _two_pages() -> list[Figure]:
    return [plotting.loss_figure(HISTORY) for _ in range(2)]


def _texts(plot: Plot) -> list[str]:
    return [
        text.get_text()
        for figure in plot.figures
        for text in figure.findobj(match=Text)
        if isinstance(text, Text)
    ]


def _shown(plot: Plot) -> bytes:
    """What a notebook would show."""
    return plot._repr_png_()  # pyrefly: ignore[protected-access]


def _height(png: bytes) -> int:
    return len(imread(io.BytesIO(png)))


def _save_pdf(path: Path) -> None:
    _ = Plot.draw(_two_pages).save(path / "a.pdf")


@pytest.fixture
def plain() -> None:
    _ = settings.replace_current(settings.Settings(latex=False))


@pytest.mark.usefixtures("plain")
class TestPlot:
    def test_it_displays_as_one_png_however_many_pages(self) -> None:
        one = _shown(Plot.draw(lambda: [plotting.loss_figure(HISTORY)]))
        two = _shown(Plot.draw(_two_pages))
        assert one.startswith(b"\x89PNG")
        assert _height(two) == 2 * _height(one)

    def test_pages_of_different_widths_stack(self) -> None:
        figures = [Figure(figsize=(3, 1)), Figure(figsize=(2, 1))]
        png = _shown(Plot(figures, latex=False))
        image = imread(io.BytesIO(png))
        assert image[-1, -1, :3] == pytest.approx(1.0)

    def test_a_pdf_has_a_page_per_figure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pages: list[object] = []
        savefig = PdfPages.savefig

        def spy(pdf: PdfPages, figure: Figure, **kwargs: str) -> None:
            pages.append(figure)
            savefig(pdf, figure, **kwargs)

        monkeypatch.setattr(PdfPages, "savefig", spy)
        path = Plot.draw(_two_pages).save(tmp_path / "new" / "a.pdf")
        assert path.read_bytes().startswith(b"%PDF")
        assert len(pages) == 2

    def test_a_png_holds_every_page(self, tmp_path: Path) -> None:
        plot = Plot.draw(_two_pages)
        png = plot.save(str(tmp_path / "a.PNG")).read_bytes()
        assert png.startswith(b"\x89PNG")
        assert _height(png) > plot.figures[0].get_figheight() * 100

    def test_other_formats_hold_one_figure(self, tmp_path: Path) -> None:
        one = Plot.draw(lambda: [plotting.loss_figure(HISTORY)])
        assert "<svg" in one.save(tmp_path / "a.svg").read_text()
        with pytest.raises(ValueError, match="2 pages"):
            _ = Plot.draw(_two_pages).save(tmp_path / "b.svg")

    def test_a_path_must_say_which_format(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match=r"\.pdf"):
            _ = Plot.draw(_two_pages).save(tmp_path / "losses")


class TestWithoutLatex:
    def test_auto_falls_back_to_stix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _without(monkeypatch, "latex")
        plot = Plot.draw(_level)
        texts = _texts(plot)
        assert not [text for text in texts if r"\textsc" in text]
        assert "Deconvolve" in texts
        assert "jet_mass" in texts
        assert r"cost_\$" in texts
        assert {
            text.get_math_fontfamily()
            for figure in plot.figures
            for text in figure.findobj(match=Text)
            if isinstance(text, Text)
        } == {"stix"}
        assert _shown(plot).startswith(b"\x89PNG")

    def test_asking_for_latex_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _without(monkeypatch, "latex")
        _ = settings.replace_current(settings.Settings(latex=True))
        with pytest.raises(RuntimeError, match=r"LaTeX.*not"):
            _ = Plot.draw(_level)

    def test_a_png_needs_dvipng_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _without(monkeypatch, "dvipng")
        assert plotting.uses_latex()
        assert not plotting.uses_latex(png=True)


@needs_tex
def test_with_latex_the_names_are_in_small_caps() -> None:
    plot = Plot.draw(_level)
    texts = _texts(plot)
    assert r"\textsc{Deconvolve}" in texts
    assert r"jet\_mass" in texts
    assert _shown(plot).startswith(b"\x89PNG")


@pytest.mark.parametrize(("latex", "percent"), [(True, r"\%"), (False, "%")])
def test_the_loss_axis_keeps_its_percent_signs(latex: bool, percent: str) -> None:
    """A bare `%` starts a LaTeX comment, so the sign would vanish."""
    with plotting.figure_style(latex=False):
        mpl.rcParams["text.usetex"] = latex
        deviation = plotting._deviation_labels((-1.0, 0.0))
    assert deviation == [f"-3.1{percent}", f"+0.0{percent}"]


def _raises() -> list[Figure]:
    raise ZeroDivisionError


@pytest.mark.usefixtures("plain")
@pytest.mark.parametrize(
    "act",
    [
        _save_pdf,
        lambda _path: _shown(Plot.draw(_two_pages)),
        lambda _path: Plot.draw(_raises),
    ],
    ids=["save", "display", "failure"],
)
def test_the_callers_style_is_left_alone(
    act: Callable[[Path], object], tmp_path: Path
) -> None:
    with mpl.rc_context(rc={"font.size": 7, "savefig.dpi": 50}):
        before: dict[str, object] = dict(mpl.rcParams)
        with contextlib.suppress(ZeroDivisionError):
            _ = act(tmp_path)
        assert dict(mpl.rcParams) == before
