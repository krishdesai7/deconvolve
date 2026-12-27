from __future__ import annotations

from typing import TYPE_CHECKING

from . import evaluate, metrics, plotting, runs, tables
from .evaluate import evaluate_run, evaluate_runs, score_populations, score_run
from .metrics import (
    SLICED_PROJECTIONS,
    SLICED_SEED,
    DeviceSamples,
    MetricSet,
    joint_entry,
    paired_metrics_per_dim,
)
from .plotting import (
    ALPHA_DECONVOLVE,
    ALPHA_FILL,
    COLOR_DECONVOLVE,
    COLOR_IBU,
    COLOR_MC,
    COLOR_NATURE,
    COLOR_OMNIFOLD,
    LOSS_YLIM_FRACTION,
    SELECTION_MMD_LINTHRESH,
    SELECTION_SMOOTHING_WINDOW,
    BaselineOverlay,
    CurveStyle,
    check_labels,
    figure_style,
    ibu_overlay,
    level_figures,
    loss_figure,
    omnifold_overlay,
    plot_levels,
    plot_losses,
    plot_selection,
    selection_figure,
    uses_latex,
)
from .runs import apply_to_runs, warn_if_no_joint
from .tables import render_metrics

if TYPE_CHECKING:
    from typing import Final

__all__: Final = (
    "ALPHA_DECONVOLVE",
    "ALPHA_FILL",
    "COLOR_DECONVOLVE",
    "COLOR_IBU",
    "COLOR_MC",
    "COLOR_NATURE",
    "COLOR_OMNIFOLD",
    "LOSS_YLIM_FRACTION",
    "SELECTION_MMD_LINTHRESH",
    "SELECTION_SMOOTHING_WINDOW",
    "SLICED_PROJECTIONS",
    "SLICED_SEED",
    "BaselineOverlay",
    "CurveStyle",
    "DeviceSamples",
    "MetricSet",
    "apply_to_runs",
    "check_labels",
    "evaluate",
    "evaluate_run",
    "evaluate_runs",
    "figure_style",
    "ibu_overlay",
    "joint_entry",
    "level_figures",
    "loss_figure",
    "metrics",
    "omnifold_overlay",
    "paired_metrics_per_dim",
    "plot_levels",
    "plot_losses",
    "plot_selection",
    "plotting",
    "render_metrics",
    "runs",
    "score_populations",
    "score_run",
    "selection_figure",
    "tables",
    "uses_latex",
    "warn_if_no_joint",
)
