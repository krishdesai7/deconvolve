"""How one observable is presented: `Observable`, and text that LaTeX accepts."""

from __future__ import annotations

import math
import operator
from typing import TYPE_CHECKING

import msgspec

if TYPE_CHECKING:
    from typing import Final, SupportsIndex


def _bin_count(value: SupportsIndex, /) -> int:
    """`value` as a plain `int`, since NumPy's would not be JSON."""
    try:
        bins: int = operator.index(value)
    except TypeError:
        raise ValueError(f"bins must be a whole number, not {value!r}") from None
    if bins < 1:
        raise ValueError(f"bins must be at least 1, not {bins}")
    return bins


class Observable(
    msgspec.Struct,
    frozen=True,
    kw_only=True,
    forbid_unknown_fields=True,
    omit_defaults=True,
):
    """What to call an observable, and which axis to draw it on.

    Purely for presentation: nothing here can change a weight or a score.

    Attributes:
        title: Printed above its panel. May contain LaTeX math. Defaults to the
            variable's name.
        symbol: Its axis label, and its row label in the report. May contain
            LaTeX math. Defaults to the variable's name.
        xlim: The axis limits, in the units the events were given in. Defaults
            to the full range of the two samples.
        bins: The number of bins. Defaults to 50.
    """

    title: str | None = None
    symbol: str | None = None
    xlim: tuple[float, float] | None = None
    bins: int | None = None

    def __post_init__(self) -> None:
        # Checked here, since a mistake found while saving a run comes too late.
        for name in ("title", "symbol"):
            text: object = getattr(self, name)
            if not isinstance(text, str | None):
                raise ValueError(  # ruff: ignore[type-check-without-type-error]
                    f"{name} must be a string, not {text!r}"
                )
        if self.xlim is not None:
            # Plain floats, since limits read off an array would not be JSON.
            low, high = (float(limit) for limit in self.xlim)
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError(f"xlim must be finite and increasing, not {self.xlim}")
            msgspec.structs.force_setattr(self, "xlim", (low, high))
        if self.bins is not None:
            msgspec.structs.force_setattr(self, "bins", _bin_count(self.bins))


_LATEX_SPECIALS: Final[dict[str, str]] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def latex_text(value: str, /) -> str:
    """Escape the characters that would end a compile or change the meaning."""
    return "".join(_LATEX_SPECIALS.get(character, character) for character in value)
