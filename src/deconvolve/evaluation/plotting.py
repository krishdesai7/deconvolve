from __future__ import annotations

import io
import logging
import re
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_pdf import FigureCanvasPdf, PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from ..coretypes import (
    EXTENDED_PRECISION,
    LOG2,
    PANEL_COLUMNS,
    PANEL_WIDTH_INCHES,
    PANELS_PER_PAGE,
    STANDARD_PRECISION,
    Objective,
    display_order,
    latex_text,
)
from ..instrumentation.settings import current
from .runs import get_weights

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence
    from logging import Logger
    from typing import Any, Final, Literal

    from matplotlib.axes import Axes
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec, SubplotSpec
    from matplotlib.typing import RcKeyType
    from numpy.typing import NDArray

    from ..coretypes import (
        DeconvolveModel,
        EventArray,
        Observable,
        Populations,
        VarInfo,
    )
    from ..data import ArrayDataset

logger: Logger = logging.getLogger(name=__name__)


@cache
def _has_latex_package(name: str, /) -> bool:
    """Whether `kpsewhich` finds `name` on the TeX search path."""
    kpsewhich: str | None = shutil.which("kpsewhich")
    if kpsewhich is None:
        return False
    found: subprocess.CompletedProcess[str] = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [kpsewhich, name], capture_output=True, text=True, check=False
    )
    return bool(found.stdout.strip())


_STYLE: Final[dict[RcKeyType, Any]] = {
    "font.family": "serif",
    "font.size": 18,
    # TrueType rather than matplotlib's default Type 3. Both are vector, but
    # Type 3 embeds glyphs as bare charprocs with no dependable encoding, so
    # text in the saved PDF cannot be searched, copied or re-edited as text --
    # and arXiv and several publishers reject it outright.
    "pdf.fonttype": 42,
    "axes.grid": True,
    "grid.color": "0.85",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.6,
    "grid.linestyle": "--",
    "lines.markerfacecolor": "none",
}


# Mathtext has no `\textsc`, but these fonts ship with Matplotlib and set text and
# math in one design, which its default pairing does not.
_WITHOUT_LATEX: Final[dict[RcKeyType, Any]] = {
    "text.usetex": False,
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
}


def _with_latex() -> dict[RcKeyType, Any]:
    """LaTeX draws every glyph, tick labels included.

    So whether Cochineal is installed as a system font is beside the point: what
    matters is whether TeX has the package. (NERSC's texlive module has it; the
    system has no font.)
    """
    style: dict[RcKeyType, Any] = {"text.usetex": True}
    if _has_latex_package("cochineal.sty"):
        style["text.latex.preamble"] = r"\usepackage{cochineal}"
    return style


def uses_latex(*, png: bool = False) -> bool:
    """Whether the settings in force, and this machine, mean LaTeX.

    `png` says the figure has to become an image, which takes `dvipng` as well.

    Raises:
        RuntimeError: The settings insist on LaTeX, and there is none.
    """
    wanted: bool | Literal["auto"] = current().latex
    if wanted is False:
        return False
    found: bool = shutil.which("latex") is not None
    if wanted is True:
        if not found:
            raise RuntimeError(
                "The settings ask for LaTeX (latex=True), but `latex` is not on "
                "the PATH. Install it, or use latex='auto'."
            )
        return True
    return found and not (png and shutil.which("dvipng") is None)


@contextmanager
def figure_style(latex: bool | None = None) -> Generator[None]:
    """Apply the package's figure style, restoring the caller's on the way out.

    Goes on every public `plot_*` function, as `@figure_style()`, and around any
    call of a `*_figure` function. It has to cover the save as well as the
    drawing: `pdf.fonttype` and the LaTeX preamble are read when the file is
    written, not when an artist is made.

    `latex=None` asks `uses_latex`.
    """
    if latex is None:
        latex = uses_latex()
    fonts: dict[RcKeyType, Any] = _with_latex() if latex else _WITHOUT_LATEX
    with mpl.rc_context(rc=_STYLE | fonts):
        yield


def _method_name(label: str, /) -> str:
    """A curve's label, in small capitals only if LaTeX is there to draw them."""
    if mpl.rcParams["text.usetex"]:
        return label
    return re.sub(pattern=r"\\textsc\{(.*?)\}", repl=r"\1", string=label)


def _plain_text(name: str, /) -> str:
    """A variable's name, escaped for whichever of the two will draw it."""
    if mpl.rcParams["text.usetex"]:
        return latex_text(name)
    return name.replace("$", r"\$")


# One place for the figure's visual hierarchy, rather than seven literals
# scattered through `_hist_ratio_panel`: Deconvolve's curve must read as the method
# under test, not a baseline drawn at equal or greater prominence.
COLOR_NATURE: Final[str] = "C1"  # Data / Truth
COLOR_MC: Final[str] = "0.35"  # Sim / Gen; dark, as it is only drawn at ALPHA_FILL
# Bright, because it is drawn as thin dots over Deconvolve's violet, and cyan
# because green against OmniFold's crimson is lost to red-green colour blindness.
COLOR_IBU: Final[str] = "#00D5E0"
COLOR_OMNIFOLD: Final[str] = "#E31A1C"  # crimson; the third baseline curve
COLOR_DECONVOLVE: Final[str] = "#6A3D9A"  # deep violet; greyscales to a dark mid-tone
# `selection.pdf`, which shares no axes with the above.
COLOR_DETECTOR_MMD: Final[str] = "C0"
COLOR_PARTICLE_MMD: Final[str] = "green"
COLOR_SELECTION: Final[str] = "C1"  # its scatter and effective sample size

ALPHA_FILL: Final[float] = 0.35  # the two filled background histograms
ALPHA_DECONVOLVE: Final[float] = 0.90


# `weighted_mmd` is the unbiased U-statistic estimator, which is negative
# roughly half the time once the two distributions actually match (MMD^2 is 0
# when P = Q, so an unbiased estimator of it must cross zero). A converged
# run's criterion curve therefore has values around and below zero right where
# selection lands. A plain log axis silently masks non-positive values, which
# hides exactly the epochs a converged run cares about; `symlog` renders those
# linearly while keeping the log compression that makes the early, large
# epochs readable. `SELECTION_MMD_LINTHRESH` sets where that linear region
# starts -- near the estimator's resolution floor (~5e-4 at m=8192, see
# `train.MMD_SUBSAMPLE`), so the linear region roughly matches the noise band
# rather than being an arbitrary cutoff.
SELECTION_MMD_LINTHRESH: Final[float] = 5e-4

# Width of the centred rolling median drawn over the raw MMD traces in
# `plot_selection`. The raw series stays visible underneath at low alpha --
# this is a legibility aid, not a smoothing of the reported criterion.
SELECTION_SMOOTHING_WINDOW: Final[int] = 5

# The equilibrium band. Every series a converged run produces sits within a
# fraction of a percent of `ln 2`, and autoscaling that band to the height of
# the axes makes a 0.4% drift look like a divergence. Fixed limits also make
# two runs' loss plots directly comparable.
LOSS_YLIM_FRACTION: Final[float] = 2.0**-4

DEFAULT_BINS: Final[int] = 50
"""Bins of an observable whose description does not say."""


class _PanelSpec(NamedTuple):
    """Everything that varies between the panels of one figure."""

    nature: EventArray
    mc: EventArray
    bins: NDArray[STANDARD_PRECISION]
    xlabel: str
    title: str


class _LevelStyle(NamedTuple):
    """Everything that differs between the detector-level and particle-level figures."""

    level: str  # "detector" / "particle", used in axis labels
    symbol: str  # "x" / "z"
    title_prefix: str  # "Detector Level" / "Particle Level"
    nature_label: str  # legend entry for the reference sample
    mc_label: str  # legend entry for the simulated sample
    height_per_dim: float  # panel height in inches; see PANEL_WIDTH_INCHES
    bins_span_both: bool  # default binning covers both samples, not just nature


class CurveStyle(NamedTuple):
    """How one method's curve is drawn, on the histogram and on the ratio."""

    label: str
    color: str
    linestyle: str
    marker: str
    linewidth: float
    zorder: int
    alpha: float = 1.0
    ratio_zorder: int = 2


class BaselineOverlay(NamedTuple):
    """A comparison baseline's weights, and how its curve is drawn.

    A list of these reaches every panel, so a third baseline costs one
    constructor rather than a new parameter in every signature on the way.

    `weights` holds one full-length weight vector **per dimension**, because
    IBU unfolds each observable separately and its weights genuinely differ
    between them. OmniFold produces one vector for every observable, so
    `omnifold_overlay` repeats it.
    """

    style: CurveStyle
    weights: list[EventArray]


# On a converged run the three curves agree nearly everywhere, so all of them have
# to be visible while drawn on top of one another. In the histogram Deconvolve is
# a wide solid band underneath, and each baseline a thin broken line over it; IBU
# goes last because its dots leave OmniFold's dash-dot showing, and not the other
# way round. The ratio panel's lines are all equally thin with open markers, so
# there Deconvolve goes on top.
_DECONVOLVE = CurveStyle(
    label=r"\textsc{Deconvolve}",
    color=COLOR_DECONVOLVE,
    linestyle="-",
    marker="o",
    linewidth=4,
    zorder=2,
    alpha=ALPHA_DECONVOLVE,
    ratio_zorder=3,
)
# Distinguished by linestyle as well as colour, so the panels survive being
# printed in greyscale.
_IBU = CurveStyle(
    label="IBU",
    color=COLOR_IBU,
    linestyle=":",
    marker="s",
    linewidth=1.8,
    zorder=4,
)
_OMNIFOLD = CurveStyle(
    label=r"\textsc{OmniFold}",
    color=COLOR_OMNIFOLD,
    linestyle="-.",
    marker="^",
    linewidth=1.8,
    zorder=3,
)


def ibu_overlay(weights: list[EventArray]) -> BaselineOverlay:
    """IBU: dotted, cyan, square markers. One weight vector per observable."""
    return BaselineOverlay(_IBU, weights)


def omnifold_overlay(weights: EventArray, dim: int) -> BaselineOverlay:
    """OmniFold: dash-dot, crimson, triangles.

    One weight vector covers every observable --- OmniFold reweights events,
    not observables --- so it is repeated across the dimensions.
    """
    return BaselineOverlay(_OMNIFOLD, [weights] * dim)


def _density(
    x: EventArray,
    edges: NDArray[np.floating],
    weights: EventArray | None = None,
    /,
) -> NDArray[EXTENDED_PRECISION]:
    """Events per unit of `x` in each bin, as a fraction of all `len(x)` events.

    `weights` must have mean 1, as every method's here do.
    """
    counts: NDArray[EXTENDED_PRECISION] = np.histogram(
        x,
        bins=edges,
        weights=None if weights is None else weights.astype(EXTENDED_PRECISION),
    )[0].astype(EXTENDED_PRECISION)
    return counts / (len(x) * np.diff(edges))


def _hist_ratio_panel(
    ax: Axes,
    ax_r: Axes,
    x_nature: EventArray,
    x_mc: EventArray,
    w_ran: EventArray,
    bins: Sequence[float] | int,
    nature_label: str,
    mc_label: str,
    xlabel: str,
    title: str,
    overlays: Sequence[tuple[CurveStyle, EventArray]] = (),
) -> None:
    """Draw one observable's densities, and their ratios to nature below.

    Every curve is events per unit of `x`, divided by its sample's whole size:
    the method unfolds a shape, and neither the number of events in the test
    split nor how much MC was generated should set a height. The size counts
    events outside the plotted range too, which `hist(density=True)` would not.
    """
    bin_edges: NDArray[np.floating] = np.histogram_bin_edges(x_nature, bins=bins)
    nature: NDArray[EXTENDED_PRECISION] = _density(x_nature, bin_edges)
    mc: NDArray[EXTENDED_PRECISION] = _density(x_mc, bin_edges)
    for density, color, label in (
        (nature, COLOR_NATURE, nature_label),
        (mc, COLOR_MC, mc_label),
    ):
        _ = ax.stairs(
            density,
            edges=bin_edges,
            fill=True,
            alpha=ALPHA_FILL,
            color=color,
            label=label,
        )
    centres: NDArray[np.floating] = (bin_edges[:-1] + bin_edges[1:]) / 2
    safe: NDArray[np.bool] = nature > 0

    def ratio_to_nature(
        density: NDArray[np.floating],
    ) -> NDArray[STANDARD_PRECISION]:
        """Per-bin ratio, NaN (so not drawn) where nature has no events."""
        ratio: NDArray[STANDARD_PRECISION] = np.full_like(
            a=density, fill_value=np.nan, dtype=STANDARD_PRECISION
        )
        ratio[safe] = density[safe] / nature[safe]
        return ratio

    _ = ax_r.plot(
        centres,
        ratio_to_nature(mc),
        color=COLOR_MC,
        marker="d",
        linestyle="--",
        alpha=ALPHA_FILL,
    )
    for style, weights in ((_DECONVOLVE, w_ran), *overlays):
        curve: NDArray[EXTENDED_PRECISION] = _density(x_mc, bin_edges, weights)
        _ = ax.stairs(
            curve,
            edges=bin_edges,
            color=style.color,
            linestyle=style.linestyle,
            linewidth=style.linewidth,
            alpha=style.alpha,
            label=_method_name(style.label),
            zorder=style.zorder,
        )
        _ = ax_r.plot(
            centres,
            ratio_to_nature(curve),
            color=style.color,
            marker=style.marker,
            linestyle="--",
            alpha=style.alpha,
            zorder=style.ratio_zorder,
        )
    # Every panel gets a label, a title and a legend, whether or not a
    # baseline overlay was drawn: `ax.legend()` runs once here, after the
    # overlay loop, and picks up whichever handles that loop created.
    _ = ax.set_ylabel(ylabel="Probability density")
    _ = ax.set_title(label=title)
    # Smaller than the other text, or five entries cover the rising edge.
    _ = ax.legend(fontsize=13, handlelength=1.5, handletextpad=0.6, labelspacing=0.35)
    _ = ax_r.axhline(y=1, color="gray", linewidth=0.5, alpha=0.75)
    width: float = 0.5
    _ = ax_r.set_ylim(bottom=1 - width, top=1 + width)
    _ = ax_r.set_ylabel(ylabel=f"Ratio to\n{nature_label}")
    # The main panel's bottom tick and the ratio panel's top tick land at the
    # same height where the two axes meet and overprint each other. `prune`
    # drops the lowest label only when it sits at the axis edge, which is
    # exactly the collision and nothing else.
    ax.yaxis.set_major_locator(locator=MaxNLocator(prune="lower"))
    # A wide observable's density is a small number, and a column of "0.0125"
    # labels costs more panel width than it is worth. Scientific notation
    # factors the magnitude out above the axis. Density axis only: the ratio
    # panel sits around 1, where an offset would be absurd.
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useMathText=True)
    _ = ax_r.set_xlabel(xlabel)


def check_labels(observables: Mapping[str, Observable], /) -> None:
    """Typeset every title and symbol, to find a mistake before it is recorded.

    Raises:
        ValueError: One of them cannot be drawn.
    """
    with figure_style():
        for name, observable in observables.items():
            for field in ("title", "symbol"):
                text: str | None = getattr(observable, field)
                if text is None:
                    continue
                figure = Figure()
                _ = figure.text(x=0.5, y=0.5, s=text)
                try:
                    figure.savefig(fname=io.BytesIO(), format="pdf")
                except (RuntimeError, ValueError) as error:
                    raise ValueError(
                        f"the {field} given for {name!r} cannot be drawn: {text}"
                    ) from error


def save_figure(figure: Figure, save_path: Path) -> None:
    """Save `figure`, trimmed to its rendered contents.

    Without `bbox_inches="tight"` the y-labels are clipped by the page edge:
    wide tick labels can push a y-label
    further left than a fixed `GridSpec` margin reserves for it. Every save
    path goes through here rather than calling `figure.savefig` directly, so
    the bbox handling cannot drift out of sync between figures.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(fname=save_path, bbox_inches="tight")
    logger.info("Saved %s", save_path)


def save_pages(figures: Sequence[Figure], /, *, save_path: Path) -> None:
    r"""Save `figures` as the successive pages of one PDF.

    One file rather than `detector_level_1.pdf`, `_2.pdf`, ...: the run
    directory keeps a single artifact per level, `\\includegraphics[page=k]`
    selects a page, and `coretypes.figure_pages` tells the report how many
    there are without opening the file. Each page is trimmed exactly as
    `save_figure` trims a single figure -- see that docstring for why the tight
    bbox is not optional.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(filename=save_path) as pdf:
        for figure in figures:
            pdf.savefig(figure=figure, bbox_inches="tight")
    logger.info("Saved %s (%d page(s))", save_path, len(figures))


_DETECTOR = _LevelStyle(
    level="detector",
    symbol="x",
    title_prefix="Detector Level",
    nature_label="Data",
    mc_label="Sim",
    height_per_dim=6.6,
    bins_span_both=False,
)
_PARTICLE = _LevelStyle(
    level="particle",
    symbol="z",
    title_prefix="Particle Level",
    nature_label="Truth",
    mc_label="Gen.",
    height_per_dim=6.6,
    bins_span_both=True,
)


class _Level(NamedTuple):
    """One physics level's figure: the samples, the weights and how to draw them."""

    nature: EventArray
    mc: EventArray
    w: EventArray
    style: _LevelStyle
    var_info: list[VarInfo] | None
    baselines: Sequence[BaselineOverlay]

    @property
    def dim(self) -> int:
        dim: int = self.nature.shape[1]
        return dim


def _described_panel(nature: EventArray, mc: EventArray, cfg: VarInfo) -> _PanelSpec:
    """A panel in the observable's own units, as its description asks."""
    shown: Observable = cfg["observable"]
    nature = nature * cfg["sigma"] + cfg["mu"]
    mc = mc * cfg["sigma"] + cfg["mu"]
    start, stop = shown.xlim or (
        min(nature.min(), mc.min()),
        max(nature.max(), mc.max()),
    )
    name: str = _plain_text(cfg["name"])
    return _PanelSpec(
        nature=nature,
        mc=mc,
        bins=np.linspace(
            start=start,
            stop=stop,
            num=(shown.bins or DEFAULT_BINS) + 1,
            dtype=STANDARD_PRECISION,
        ),
        xlabel=name if shown.symbol is None else shown.symbol,
        # No "(detector/particle level)" suffix here: at a 4-inch panel
        # width in the grid `_plot_level` lays out, repeating it on all
        # twelve panels made adjacent titles overlap (worst case 109.5px).
        # `_plot_level`'s `figure.suptitle` states the level once for the
        # whole figure instead.
        title=name if shown.title is None else shown.title,
    )


def _panel_spec(level: _Level, i: int) -> _PanelSpec:
    """Decide what dimension `i` shows: the arrays, binning, and labels."""
    nature_i: EventArray = level.nature[:, i]
    mc_i: EventArray = level.mc[:, i]
    if level.var_info is not None:
        return _described_panel(nature_i, mc_i, level.var_info[i])

    style: _LevelStyle = level.style
    lo: STANDARD_PRECISION = (
        min(nature_i.min(), mc_i.min()) if style.bins_span_both else nature_i.min()
    )
    hi: STANDARD_PRECISION = (
        max(nature_i.max(), mc_i.max()) if style.bins_span_both else nature_i.max()
    )
    return _PanelSpec(
        nature=nature_i,
        mc=mc_i,
        bins=np.linspace(
            start=lo, stop=hi, num=DEFAULT_BINS + 1, dtype=STANDARD_PRECISION
        ),
        xlabel=(
            f"${style.symbol}_{{{i}}}$ ({style.level} level)"
            if level.dim > 1
            else f"{style.symbol} ({style.level} level)"
        ),
        # `_plot_level`'s `figure.suptitle` already states `style.title_prefix`
        # once for the whole figure, so a panel title would duplicate it.
        # `dim > 1` still names which dimension a panel is; `dim == 1` has
        # nothing left to say.
        title=(f"Dim {i}" if level.dim > 1 else ""),
    )


def _draw_panel(figure: Figure, cell: SubplotSpec, level: _Level, i: int) -> None:
    """Draw dimension `i`'s stacked hist+ratio panel into `cell`."""
    inner_grid: GridSpecFromSubplotSpec = cell.subgridspec(
        nrows=2, ncols=1, height_ratios=[3, 1], hspace=0.0
    )
    ax: Axes = figure.add_subplot(inner_grid[0])
    ax_r: Axes = figure.add_subplot(inner_grid[1], sharex=ax)
    ax.tick_params(labelbottom=False)

    panel: _PanelSpec = _panel_spec(level, i)
    _hist_ratio_panel(
        ax,
        ax_r,
        x_nature=panel.nature,
        x_mc=panel.mc,
        w_ran=level.w,
        bins=panel.bins.tolist(),
        nature_label=level.style.nature_label,
        mc_label=level.style.mc_label,
        xlabel=panel.xlabel,
        title=panel.title,
        overlays=[(b.style, b.weights[i]) for b in level.baselines],
    )


def _page_figure(
    level: _Level, indices: Sequence[int], page: int, pages: int
) -> Figure:
    """One page of the level figure: up to `PANELS_PER_PAGE` panels."""
    ncols: int = min(PANEL_COLUMNS, len(indices))
    nrows = int(np.ceil(len(indices) / ncols))
    figure = Figure(
        figsize=(PANEL_WIDTH_INCHES * ncols, level.style.height_per_dim * nrows)
    )
    figure.canvas = FigureCanvasPdf(figure)
    # Absolute margins in inches do not survive a figure whose height varies
    # with `nrows`; `tight_layout` at the end replaces them. Row/column spacing
    # goes through `tight_layout`'s own `h_pad` below rather than an `hspace=`
    # here: passing `hspace` marks this `GridSpec` as "locally modified"
    # (`GridSpec.locally_modified_subplot_params`), which makes `tight_layout`
    # treat every nested Axes as unrecognized and silently fall back to
    # Matplotlib's default (too-small) margins instead of computed ones --
    # visible as axis labels rendered off the left edge of the page.
    outer_grid: GridSpec = figure.add_gridspec(nrows=nrows, ncols=ncols)
    # States the level once per page instead of on every panel title -- see
    # `_panel_spec`. The page counter only appears when there is more than
    # one page.
    title: str = (
        level.style.title_prefix
        if pages == 1
        else f"{level.style.title_prefix} ({page} of {pages})"
    )
    _ = figure.suptitle(t=title, fontsize="x-large", y=0.995)

    for position, i in enumerate(iterable=indices):
        _draw_panel(figure, outer_grid[position // ncols, position % ncols], level, i)
    # `rect`'s top leaves a fixed-fraction band for the suptitle that
    # `tight_layout`'s own margin computation does not know to reserve --
    # verified (see the test below) not to collide with the top row's panel
    # titles across 1-, 2- and 12-panel grids.
    figure.tight_layout(h_pad=2.0, rect=(0.0, 0.0, 1.0, 0.96))
    return figure


def _level_pages(level: _Level, variables: Sequence[str] | None = None) -> list[Figure]:
    r"""Draw one stacked hist+ratio panel per dimension, paginated.

    Panels are ordered by `display_order` on `variables` (or the `dim_i`
    identity for a non-jet run) rather than by raw column index, and split
    `PANELS_PER_PAGE` to a page across several figures, which are saved
    as ONE multi-page PDF.

    Pagination keeps the panels legible: `\includegraphics` scales a figure
    to fit its text block and every font scales with it, so a twelve-panel
    12x24in figure would render its 18pt labels at 5pt. `figure_pages` gives
    the same per-page count `report.py` needs to know how many
    `\includegraphics[page=...]` blocks to emit, without opening the file.
    """
    order: Sequence[int] = display_order(
        variables if variables is not None else [f"dim_{i}" for i in range(level.dim)]
    )
    chunks: list[Sequence[int]] = [
        order[i : i + PANELS_PER_PAGE] for i in range(0, len(order), PANELS_PER_PAGE)
    ]
    return [
        _page_figure(level, chunk, page, len(chunks))
        for page, chunk in enumerate(iterable=chunks, start=1)
    ]


def level_figures(
    test: Populations,
    weights: EventArray,
    level: Literal["detector", "particle"],
    *,
    var_info: list[VarInfo] | None = None,
    baselines: Sequence[BaselineOverlay] = (),
    variables: Sequence[str] | None = None,
) -> list[Figure]:
    """One physics level, as one figure per page.

    Raises:
        MissingTruthError: `level` is the particle level, and there is no truth.
    """
    if level == "detector":
        drawn = _Level(test.data, test.mc.x, weights, _DETECTOR, var_info, baselines)
    else:
        drawn = _Level(
            test.require_truth(), test.mc.z, weights, _PARTICLE, var_info, baselines
        )
    return _level_pages(drawn, variables)


@figure_style()
def plot_levels(
    test_dataset: ArrayDataset,
    g: DeconvolveModel,
    detector_path: Path = Path("plots/detector_level.pdf"),
    particle_path: Path = Path("plots/particle_level.pdf"),
    var_info: list[VarInfo] | None = None,
    baselines: Sequence[BaselineOverlay] = (),
    variables: tuple[str, ...] | None = None,
) -> None:
    """Draw both physics levels from one partition and generator evaluation."""
    test: Populations = test_dataset.as_arrays().partition()
    weights: EventArray = get_weights(g, z_gen=test.mc.z)
    paths: tuple[tuple[Literal["detector", "particle"], Path], ...] = (
        ("detector", detector_path),
        ("particle", particle_path),
    )
    for level, save_path in paths:
        figures: list[Figure] = level_figures(
            test,
            weights,
            level,
            var_info=var_info,
            baselines=baselines,
            variables=variables,
        )
        save_pages(figures, save_path=save_path)


@figure_style()
def plot_losses(
    history: dict[str, list[float]],
    save_path: Path = Path("plots/losses.pdf"),
    objective: Objective = Objective.bce,
) -> None:
    """Draw the training history to a file."""
    save_figure(loss_figure(history, objective), save_path=Path(save_path))


def loss_figure(
    history: dict[str, list[float]], objective: Objective = Objective.bce
) -> Figure:
    """The training history: how close the two networks stay to equilibrium."""
    if objective == Objective.wasserstein:
        return _critic_gap_figure(history)
    epochs: NDArray[np.uintc] = np.arange(len(history["train_d"]), dtype=np.uintc)

    figure: Figure = Figure(figsize=(8, 5))
    figure.canvas = FigureCanvasPdf(figure)
    # argument must be positional only.
    ax: Axes = figure.add_subplot(111)
    train_d: NDArray[STANDARD_PRECISION] = np.array(
        object=history["train_d"],
        dtype=STANDARD_PRECISION,
    )
    val_d: NDArray[STANDARD_PRECISION] = np.array(
        object=history["val_d"], dtype=STANDARD_PRECISION
    )
    train_g: NDArray[STANDARD_PRECISION] = np.array(
        object=history["train_g"], dtype=STANDARD_PRECISION
    )
    _ = ax.plot(epochs, train_d, label="Train D", color="C0", ls=":", lw=1)
    _ = ax.plot(epochs, train_g, label="Train G", color="C1", ls=":", lw=1)
    # One validation curve, because there is one validation number: `eval_step`
    # scores both networks with a single weighted BCE, so a "Val G" line would
    # be this one drawn twice. Older runs carry a `val_g` key holding exactly
    # that copy --- it is deliberately not read.
    _ = ax.plot(epochs, val_d, label="Val D", color="C0", ls="--", lw=3, alpha=0.5)
    _ = ax.axhline(y=LOG2, color="gray", lw=1)  # no `label`: it is a tick, not a series

    _ = ax.set_ylim(
        bottom=LOG2 * (1 - LOSS_YLIM_FRACTION), top=LOG2 * (1 + LOSS_YLIM_FRACTION)
    )
    # Invariant: `offsets` is symmetric and odd-length, which is the only
    # reason `len(offsets) // 2` is the index of the zero offset -- i.e. the
    # only reason the $\ln 2$ label below lands on the $\ln 2$ tick.
    offsets: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0)
    ticks: list[float] = [LOG2 * (1 + k * 2.0**-5) for k in offsets]
    _ = ax.set_yticks(ticks=ticks)
    _ = ax.set_yticklabels(
        labels=[
            r"$\ln 2$" if i == len(offsets) // 2 else f"{t:.4f}"
            for i, t in enumerate(iterable=ticks)
        ]
    )

    # The same positions as a percentage deviation, so a reader sees "within
    # 1% of equilibrium" without doing the arithmetic.
    deviation: Axes = ax.twinx()
    _ = deviation.set_ylim(*ax.get_ylim())
    _ = deviation.set_yticks(ticks=ticks)
    _ = deviation.set_yticklabels(labels=_deviation_labels(offsets))
    _ = deviation.set_ylabel(ylabel=r"Deviation from $\ln 2$")

    _ = ax.set_xlabel(xlabel="Epoch")
    _ = ax.set_ylabel(ylabel="Weighted BCE")
    _ = ax.set_title(label="Training History")
    _ = ax.legend()

    figure.tight_layout()
    return figure


def _deviation_labels(offsets: Sequence[float], /) -> list[str]:
    return [_plain_text(f"{k * 2.0**-5 * 100:+.1f}%") for k in offsets]


def _critic_gap_figure(history: dict[str, list[float]]) -> Figure:
    """The Wasserstein history, sign-flipped back to the gap the critic ascends.

    The columns hold the critic's loss, `-(E_data f - E_sim,w f)`, so the
    negation is the W1 estimate: positive, and zero at equilibrium rather than
    at ln 2. There is no fixed scale to centre on, so the axis autoscales.
    """
    epochs: NDArray[np.uintc] = np.arange(len(history["train_d"]), dtype=np.uintc)
    figure: Figure = Figure(figsize=(8, 5))
    figure.canvas = FigureCanvasPdf(figure)
    ax: Axes = figure.add_subplot(111)
    for key, label, color, ls, lw, alpha in (
        ("train_d", "Train D", "C0", ":", 1, 1.0),
        ("train_g", "Train G", "C1", ":", 1, 1.0),
        ("val_d", "Val D", "C0", "--", 3, 0.5),
    ):
        gap: NDArray[STANDARD_PRECISION] = -np.array(
            object=history[key], dtype=STANDARD_PRECISION
        )
        _ = ax.plot(epochs, gap, label=label, color=color, ls=ls, lw=lw, alpha=alpha)
    _ = ax.axhline(y=0.0, color="gray", lw=1)
    _ = ax.set_xlabel(xlabel="Epoch")
    _ = ax.set_ylabel(ylabel=r"Critic gap ($W_1$ estimate)")
    _ = ax.set_title(label="Training History")
    _ = ax.legend()
    figure.tight_layout()
    return figure


def _rolling_median(
    values: NDArray[STANDARD_PRECISION], window: int, /
) -> NDArray[STANDARD_PRECISION]:
    """Centred rolling median, edges held at the nearest full window.

    Invariant: `window` must be ODD. An even one pads `window // 2` on both
    sides and so shifts the output half a sample rather than centring it.
    The only caller passes `SELECTION_SMOOTHING_WINDOW`, which is 5.
    """
    pad: int = window // 2
    padded: NDArray[STANDARD_PRECISION] = np.pad(
        array=values, pad_width=pad, mode="edge"
    )
    return np.array(
        object=[np.median(a=padded[i : i + window]) for i in range(values.size)],
        dtype=STANDARD_PRECISION,
    )


def _mmd_series(
    ax: Axes,
    epochs: NDArray[np.uintc],
    values: NDArray[STANDARD_PRECISION],
    *,
    color: str,
    ls: str,
    label: str,
) -> None:
    """Raw trace at low alpha, rolling median on top carrying the label."""
    _ = ax.plot(epochs, values, color=color, ls=ls, lw=1, alpha=0.3)
    smoothed: NDArray[STANDARD_PRECISION] = _rolling_median(
        values, SELECTION_SMOOTHING_WINDOW
    )
    _ = ax.plot(epochs, smoothed, color=color, ls=ls, lw=2, label=label)


def _mmd_scatter(ax: Axes, history: dict[str, list[float]], best_epoch: int) -> None:
    """Detector-vs-particle scatter: the correlation two overlaid noisy time
    series cannot show. Only drawn when a particle-level curve exists.

    Lives in its own axes in the figure's right column rather than as an
    `inset_axes` over the MMD panel: an opaque box sitting on top of the
    curves it is meant to explain would hide exactly the criterion points it
    is there to relate.
    """
    detector = np.array(history["val_mmd"], dtype=STANDARD_PRECISION)
    particle = np.array(history["val_mmd_particle"], dtype=STANDARD_PRECISION)
    _ = ax.scatter(detector, particle, s=8, alpha=0.6, color=COLOR_SELECTION)
    if 0 <= best_epoch < detector.size:
        _ = ax.scatter(
            x=detector[best_epoch], y=particle[best_epoch], s=40, color="k", marker="x"
        )
    _ = ax.set_xlabel(xlabel="Detector MMD$^2$", fontsize="x-small")
    _ = ax.set_ylabel(ylabel="Particle MMD$^2$", fontsize="x-small")
    ax.tick_params(labelsize="x-small")


def _mmd_values(history: dict[str, list[float]]) -> NDArray[STANDARD_PRECISION]:
    """Every plotted raw MMD value, detector and particle (when present)."""
    detector = np.array(history["val_mmd"], dtype=STANDARD_PRECISION)
    if "val_mmd_particle" in history:
        particle = np.array(history["val_mmd_particle"], dtype=STANDARD_PRECISION)
        return np.concatenate([detector, particle])
    return detector


def _mmd_ylim(history: dict[str, list[float]]) -> tuple[float, float]:
    """Y-limits sized to the plotted data, not to the resolution floor.

    Fixing the view's lower bound to the floor's `ymin=0` would let an empty
    floor band dominate the panel on a run whose data sits well above it, and
    crush every curve into a fraction of the height. Padding 20% past the
    data's own min/max instead lets the floor be clipped by the view -- still
    drawn, just not the majority of the panel. Padding is taken as a fraction
    of `abs(value)` rather than a flat multiply, so it still widens (not
    narrows) the view when the unbiased MMD estimator's noise puts the
    extreme value below zero.
    """
    values: NDArray[STANDARD_PRECISION] = _mmd_values(history)
    data_min = float(values.min())
    data_max = float(values.max())
    bottom: float = data_min - 0.2 * abs(data_min)
    top: float = data_max + 0.2 * abs(data_max)
    return bottom, top


def _mmd_panel(ax: Axes, history: dict[str, list[float]], best_epoch: int) -> None:
    """Top panel: detector (criterion) and particle (diagnostic) MMD^2, each
    as a raw trace plus a rolling median, the resolution floor shaded, and the
    selected epoch marked. Y-limits are sized to the data (see `_mmd_ylim`);
    the legend is drawn separately, in the figure's right column."""
    epochs: NDArray[np.uintc] = np.arange(len(history["val_mmd"]), dtype=np.uintc)

    _mmd_series(
        ax,
        epochs,
        values=np.array(object=history["val_mmd"], dtype=STANDARD_PRECISION),
        color=COLOR_DETECTOR_MMD,
        ls="-",
        label="Detector MMD$^2$ (criterion)",
    )
    if "val_mmd_particle" in history:
        _mmd_series(
            ax,
            epochs,
            values=np.array(
                object=history["val_mmd_particle"], dtype=STANDARD_PRECISION
            ),
            color=COLOR_PARTICLE_MMD,
            ls="--",
            label="Particle MMD$^2$ (diagnostic)",
        )

    _ = ax.axhspan(
        ymin=0,
        ymax=SELECTION_MMD_LINTHRESH,
        color="0.85",
        zorder=0,
        label="estimator resolution floor",
    )
    if best_epoch >= 0:
        _ = ax.axvline(
            x=best_epoch,
            color="k",
            ls=":",
            lw=1,
            label=f"selected (epoch {best_epoch + 1})",
        )
    ax.set_yscale(value="symlog", linthresh=SELECTION_MMD_LINTHRESH)
    _ = ax.set_ylabel(ylabel=r"MMD$^2$")
    ax.tick_params(axis="x", labelbottom=False)
    _ = ax.set_ylim(*_mmd_ylim(history))
    _clip_ticks_to_view(ax)


def _clip_ticks_to_view(ax: Axes) -> None:
    """Drop major y-ticks the locator placed outside the current view.

    `SymmetricalLogLocator` generates a fixed decade ladder around
    `linthresh` regardless of how narrow the data range actually is -- a
    real run's detector MMD^2 can sit entirely within one decade, and the
    unfiltered ladder then draws tick labels far above the axes, off the top
    of the figure. `get_yticks()` already evaluates the locator against the
    current view; this just keeps the ones inside it.
    """
    low, high = ax.get_ylim()
    ticks: NDArray[np.floating] = np.asarray(ax.get_yticks())
    in_view: NDArray[np.floating] = ticks[(ticks >= low) & (ticks <= high)]
    if in_view.size:
        _ = ax.set_yticks(ticks=in_view)


def _ess_panel(ax: Axes, history: dict[str, list[float]]) -> None:
    """Bottom panel: effective sample size as a percentage of epoch 0. A
    falling MMD bought by a collapsing ESS is not an improvement."""
    epochs: NDArray[np.uintc] = np.arange(len(history["val_ess"]), dtype=np.uintc)
    ess: NDArray[STANDARD_PRECISION] = np.array(
        object=history["val_ess"], dtype=STANDARD_PRECISION
    )
    ess_pct: NDArray[STANDARD_PRECISION] = 100 * ess / ess[0]

    _ = ax.plot(epochs, ess_pct, color=COLOR_SELECTION, lw=1.5)
    _ = ax.set_xlabel(xlabel="Epoch")
    # Rotated 90 deg, a label's rendered height is set by its *longest line's
    # width*, not by the font size alone. This panel is short (height-ratio 3),
    # so a second label line, "(% of epoch 0)", is
    # clipped. The first line alone at 10pt fits without stealing height from
    # the panel.
    _ = ax.set_ylabel(ylabel="Effective sample size", fontsize=10)
    low: float = min(float(ess_pct.min()), 100.0)
    high: float = max(float(ess_pct.max()), 100.0)
    pad: float = 0.05 * (high - low if high > low else 1.0)
    _ = ax.set_ylim(bottom=low - pad, top=high + pad)
    _clip_ticks_to_view(ax)


def _selection_legend(legend_ax: Axes, mmd_ax: Axes) -> None:
    """Draw the MMD panel's legend into its own axes instead of `mmd_ax`.

    `legend_ax` carries no data of its own -- it exists to host the legend at
    a fixed spot in the figure's right column, entirely outside both plotted
    panels, so it is turned off rather than left with empty spines and ticks.
    """
    handles, labels = mmd_ax.get_legend_handles_labels()
    _ = legend_ax.axis("off")
    _ = legend_ax.legend(handles=handles, labels=labels, loc="center", frameon=True)


@figure_style()
def plot_selection(
    history: dict[str, list[float]],
    best_epoch: int,
    save_path: Path = Path("plots/selection.pdf"),
) -> None:
    """Draw how the epoch was selected to a file."""
    save_figure(selection_figure(history, best_epoch), save_path=Path(save_path))


def selection_figure(history: dict[str, list[float]], best_epoch: int) -> Figure:
    """Two panels answering three separate questions: which epoch was
    selected and does the criterion justify it (top left); does the
    truth-free detector-level criterion track the particle-level one, shown
    as a correlation scatter rather than two overlaid noisy time series
    (bottom right, when truth is available); and did the effective sample
    size collapse while MMD fell (bottom left).

    Detector-level MMD is the criterion; particle-level is the diagnostic.
    The particle curve is absent for a real measurement, which has no truth
    to score against, so it -- and the scatter it feeds -- are optional.

    The legend lives in its own axes in the top right, rather than inside
    or beside the MMD axes, so it neither covers the data nor competes with
    the scatter panel for the same space.
    """
    figure: Figure = Figure(figsize=(9, 6))
    figure.canvas = FigureCanvasPdf(figure)
    has_particle: bool = "val_mmd_particle" in history

    # Neither the outer 1x2 split nor either nested column passes an
    # explicit `wspace`/`hspace` to `add_gridspec` itself -- only to a
    # `SubplotSpec.subgridspec` nested inside a cell. `tight_layout` marks a
    # `GridSpec` "locally modified" (falling back to undersized margins)
    # exactly when spacing is set on the gridspec it inspects directly; a
    # nested subgridspec's own spacing does not trip that check. `_draw_panel`
    # above uses the same trick for the same reason.
    outer: GridSpec = figure.add_gridspec(nrows=1, ncols=2, width_ratios=[7, 4])
    left: GridSpecFromSubplotSpec = outer[0].subgridspec(
        nrows=2, ncols=1, height_ratios=[7, 3], hspace=0.08
    )
    # The first argument of `add_subplot` must be positional only.
    mmd_ax: Axes = figure.add_subplot(left[0])
    ess_ax: Axes = figure.add_subplot(left[1], sharex=mmd_ax)

    right_rows: int = 2 if has_particle else 1
    right: GridSpecFromSubplotSpec = outer[1].subgridspec(
        nrows=right_rows,
        ncols=1,
        height_ratios=[1, 1] if has_particle else [1],
        hspace=0.35,
    )
    # The first argument of `add_subplot` must be positional only.
    legend_ax: Axes = figure.add_subplot(right[0])

    _mmd_panel(mmd_ax, history, best_epoch)
    _ess_panel(ess_ax, history)
    _selection_legend(legend_ax, mmd_ax)
    if has_particle:
        # The first argument of `add_subplot` must be positional only.
        scatter_ax: Axes = figure.add_subplot(right[1])
        _mmd_scatter(scatter_ax, history, best_epoch)

    figure.tight_layout()
    return figure
