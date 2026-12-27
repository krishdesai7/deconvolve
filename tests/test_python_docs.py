"""The Python page's examples have to work as written."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import deconvolve as dcv
import pytest

from tests._api import SMALL, toy_arrays

if TYPE_CHECKING:
    from deconvolve import Unfolding

PAGE = Path(__file__).parents[1] / "docs" / "user-guide" / "python.md"
BLOCK = re.compile(
    r"^(?P<skip><!-- no-run -->\n)?```python\n(?P<code>.*?)^```$",
    re.DOTALL | re.MULTILINE,
)
REDUCED = {key: SMALL[key] for key in ("n_epochs", "hidden_units", "batch_size")}


@pytest.mark.slow
def test_every_example_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In order and in one namespace, as a reader would, but with small networks."""
    unfold = dcv.unfold

    def small_unfold(*args: Any, **kwargs: Any) -> Unfolding:
        return unfold(*args, **{**kwargs, **REDUCED})

    monkeypatch.setattr(dcv, "unfold", small_unfold)
    monkeypatch.chdir(tmp_path)
    blocks = list(BLOCK.finditer(PAGE.read_text(encoding="utf-8")))
    assert len(blocks) > 8
    namespace: dict[str, Any] = toy_arrays()
    try:
        for block in blocks:
            code = compile(block["code"], str(PAGE), "exec")
            if block["skip"] is None:
                exec(code, namespace)  # ruff: ignore[exec]
    finally:
        dcv.Config.set(progress=True)
