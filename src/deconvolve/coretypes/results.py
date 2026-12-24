from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from typing import Literal

    from .events import Populations
    from .types import EventArray, JointMetricRecord, MetricRecord


class UnfoldingPopulations(NamedTuple):
    """`fit` is train+val; `test` is the held-out split."""

    fit: Populations
    test: Populations


@dataclass(frozen=True, slots=True)
class VariableOutcome:
    variable_name: str
    status: Literal["completed", "skipped"]
    n_bins: int
    _: KW_ONLY
    skip_reason: str | None = None


@dataclass(frozen=True, eq=False, slots=True)
class IBUResult:
    metrics: dict[str, MetricRecord]
    variable_names: tuple[str, ...]
    weights: EventArray
    outcomes: tuple[VariableOutcome, ...]
    # Scored with the product of the per-variable weights; see
    # `baselines.ibu.joint_weights`.
    joint: dict[str, JointMetricRecord]
