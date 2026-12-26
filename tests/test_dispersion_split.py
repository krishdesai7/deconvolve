"""`dispersion_split.py` fits its references once, on the first run's sample."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from benchmarks.dispersion_split import _load_configs
from tests._run_config import run_config_dict

if TYPE_CHECKING:
    from pathlib import Path


def test_runs_with_different_mc_ratios_are_refused(tmp_path: Path) -> None:
    runs: list[Path] = []
    for ratio in (1.0, 5.0):
        run: Path = tmp_path / f"ratio_{ratio}"
        run.mkdir()
        config: str = json.dumps(run_config_dict(mc_ratio=ratio))
        _ = (run / "config.json").write_text(config)
        runs.append(run)
    with pytest.raises(SystemExit, match="mc_ratio"):
        _ = _load_configs(runs)
