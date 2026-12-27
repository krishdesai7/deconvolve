"""Figures that display themselves in a notebook."""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.image import imread, imsave

from ..evaluation.plotting import figure_style, save_figure, save_pages, uses_latex

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Final

    from matplotlib.figure import Figure
    from numpy.typing import NDArray

DISPLAY_DPI: Final = 100
SAVE_DPI: Final = 200


class Plot:
    """One or more pages of a figure, shown as an image in a notebook.

    Attributes:
        figures: The Matplotlib figures, one per page, to change as you like.
    """

    figures: tuple[Figure, ...]

    def __init__(self, figures: Sequence[Figure], /, *, latex: bool) -> None:
        self.figures = tuple(figures)
        # Matplotlib reads part of the style only when it renders, so a figure
        # has to be rendered under the style it was drawn in.
        self._latex: bool = latex

    @classmethod
    def draw(cls, build: Callable[[], Sequence[Figure]], /) -> Plot:
        """Call `build` in the package's style, and keep what it draws."""
        latex: bool = uses_latex(png=True)
        with figure_style(latex):
            return cls(build(), latex=latex)

    def save(self, path: str | Path, /) -> Path:
        """Write the figure, in the format the path's extension names.

        A PDF has one page per figure, and a PNG has them one above another. Any
        other format Matplotlib knows holds a single figure.

        Raises:
            ValueError: The path has no extension, or its format cannot hold
                this many pages.
        """
        path = Path(path).expanduser()
        suffix: str = path.suffix.lower()
        if not suffix:
            raise ValueError(f"{path} needs an extension, such as .pdf or .png")
        if suffix not in {".pdf", ".png"} and len(self.figures) > 1:
            raise ValueError(
                f"this figure has {len(self.figures)} pages, which only .pdf and "
                f".png can hold, not {suffix}"
            )
        with figure_style(self._latex):
            if suffix == ".pdf":
                save_pages(self.figures, save_path=path)
            elif suffix == ".png":
                path.parent.mkdir(parents=True, exist_ok=True)
                _ = path.write_bytes(self._png(SAVE_DPI))
            else:
                save_figure(self.figures[0], save_path=path)
        return path

    def _repr_png_(self) -> bytes:
        """What Jupyter shows."""
        with figure_style(self._latex):
            return self._png(DISPLAY_DPI)

    def _png(self, dpi: int, /) -> bytes:
        """Every page as one image, narrower ones padded with white."""
        pages: list[NDArray[np.floating]] = []
        for figure in self.figures:
            buffer = io.BytesIO()
            figure.savefig(
                buffer, format="png", dpi=dpi, bbox_inches="tight", facecolor="white"
            )
            if len(self.figures) == 1:
                return buffer.getvalue()
            _ = buffer.seek(0)
            pages.append(imread(buffer))
        width: int = max(page.shape[1] for page in pages)
        padded: list[NDArray[np.floating]] = [
            np.pad(
                page,
                ((0, 0), (0, width - page.shape[1]), (0, 0)),
                constant_values=1.0,
            )
            for page in pages
        ]
        stacked = io.BytesIO()
        imsave(stacked, np.concatenate(padded), format="png")
        return stacked.getvalue()
