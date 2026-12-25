"""The Rich tables a metrics file is printed as."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import Console
from rich.table import Table

from ..coretypes import JOINT_METRICS_KEY, METRIC_DISPLAY_SCALE

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any


_METRIC_LABELS: tuple[tuple[str, str], ...] = (
    ("wasserstein", "Wasserstein"),
    ("jensenshannon", "JS div"),
    ("triangular", "Delta"),
)


def render_metrics(
    run_name: str,
    metrics: dict[str, Any],
    var_names: list[str],
    console: Console | None = None,
    /,
) -> None:
    """Render evaluation metrics as one Rich table per available level.

    The level's joint (sliced Wasserstein) row, when the file has one, closes
    its table.
    """
    active_console: Console = console or Console()
    joint: Mapping[str, Any] = metrics.get(JOINT_METRICS_KEY, {})
    for level in ("detector", "particle"):
        level_metrics: list[tuple[str, Any]] = [
            (var, metrics[f"{level}_{var}"])
            for var in var_names
            if f"{level}_{var}" in metrics
        ]
        if level_metrics:
            active_console.print(
                _metrics_table(run_name, level, level_metrics, joint.get(level))
            )


def _metrics_table(
    run_name: str,
    level: str,
    level_metrics: list[tuple[str, Any]],
    joint: Mapping[str, Any] | None = None,
    /,
) -> Table:
    """One level's metrics, one row per (variable, metric), scaled for display."""
    table = Table(
        title=f"{run_name} — {level.title()} level",
        caption=f"All distances x{METRIC_DISPLAY_SCALE:g}",
    )
    table.add_column(header="Variable")
    table.add_column(header="Metric")
    table.add_column(header="Before", justify="right")
    table.add_column(header="After", justify="right")
    table.add_column(header="Improvement", justify="right")
    for var, m in level_metrics:
        for i, (key, label) in enumerate(_METRIC_LABELS):
            table.add_row(
                var if i == 0 else "",
                label,
                f"{m[f'{key}_before'] * METRIC_DISPLAY_SCALE:.4f}",
                f"{m[f'{key}_after'] * METRIC_DISPLAY_SCALE:.4f}",
                f"{m[f'{key}_improvement_pct']:+.1f}%",
            )
    if joint is not None:
        table.add_section()
        table.add_row(
            "all (joint)",
            "Sliced W",
            f"{joint['sliced_wasserstein_before'] * METRIC_DISPLAY_SCALE:.4f}",
            f"{joint['sliced_wasserstein_after'] * METRIC_DISPLAY_SCALE:.4f}",
            f"{joint['sliced_wasserstein_improvement_pct']:+.1f}%",
        )
    return table
