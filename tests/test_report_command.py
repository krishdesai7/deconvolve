"""Tests for `deconvolve report` redrawing the figures when they are stale.

Neither the drawing nor `pdflatex` runs: what is exercised is the decision to
redraw, which rests on the hashes in `artifacts/inputs.json`.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest
from deconvolve.reporting import report as reporting
from deconvolve.reporting.inputs import recording
from deconvolve.workflows import report as report_workflow
from deconvolve.workflows.report import report_run
from deconvolve.workflows.train import figure_inputs

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def redrawn(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Stub the redraw, the compile and the cache check; record each redraw."""
    calls: list[Path] = []

    def fake_plot_run(run_dir: Path, /) -> None:
        calls.append(run_dir)
        with recording(run_dir, "figures", figure_inputs(run_dir)):
            for name in ("detector_level", "particle_level", "losses"):
                _ = (run_dir / "artifacts" / f"{name}.pdf").write_bytes(b"drawn")

    def fake_compile(_source: Path, _artifacts: Path, run_dir: Path, /) -> None:
        _ = (run_dir / "report.pdf").write_bytes(b"%PDF-1.5")

    def nothing_missing(_variables: object, /) -> list[str]:
        return []

    monkeypatch.setattr(report_workflow, "plot_run", fake_plot_run)
    monkeypatch.setattr(report_workflow, "missing_jet_caches", nothing_missing)
    monkeypatch.setattr(reporting, "_compile", fake_compile)
    return calls


def _add_omnifold(run_dir: Path, value: float = 1.0) -> None:
    np.savez(run_dir / "artifacts" / "omnifold_weights.npz", weights=np.full(4, value))


def test_a_run_with_no_record_is_redrawn_once(
    reference_run: Path, redrawn: list[Path]
) -> None:
    _ = report_run(reference_run)
    _ = report_run(reference_run)

    assert redrawn == [reference_run]


def test_a_baseline_added_or_changed_redraws(
    reference_run: Path, redrawn: list[Path]
) -> None:
    _ = report_run(reference_run)
    _add_omnifold(reference_run)
    _ = report_run(reference_run)
    assert len(redrawn) == 2

    # The same weights written again are the same figures.
    _add_omnifold(reference_run)
    _ = report_run(reference_run)
    assert len(redrawn) == 2

    _add_omnifold(reference_run, value=2.0)
    _ = report_run(reference_run)
    assert len(redrawn) == 3

    (reference_run / "artifacts" / "omnifold_weights.npz").unlink()
    _ = report_run(reference_run)
    assert len(redrawn) == 4


def test_a_deleted_figure_is_redrawn(reference_run: Path, redrawn: list[Path]) -> None:
    _ = report_run(reference_run)
    (reference_run / "artifacts" / "losses.pdf").unlink()

    _ = report_run(reference_run)

    assert len(redrawn) == 2


def test_a_copied_run_is_not_redrawn(
    reference_run: Path, redrawn: list[Path], tmp_path: Path
) -> None:
    _ = report_run(reference_run)
    copy: Path = tmp_path / "elsewhere" / reference_run.name
    _ = shutil.copytree(reference_run, copy, copy_function=shutil.copyfile)

    _ = report_run(copy)

    assert redrawn == [reference_run]


def test_no_compile_leaves_the_figures_alone(
    reference_run: Path, redrawn: list[Path]
) -> None:
    _ = report_run(reference_run, compile_pdf=False)

    assert redrawn == []


def test_missing_jet_data_stops_rather_than_downloading(
    reference_run: Path, redrawn: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def all_missing(variables: tuple[str, ...], /) -> list[str]:
        return list(variables)

    monkeypatch.setattr(report_workflow, "missing_jet_caches", all_missing)

    with pytest.raises(FileNotFoundError, match="deconvolve plot"):
        _ = report_run(reference_run)

    assert redrawn == []


def test_up_to_date_figures_do_not_need_the_jet_data(
    reference_run: Path, redrawn: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = report_run(reference_run)

    def all_missing(variables: tuple[str, ...], /) -> list[str]:
        return list(variables)

    monkeypatch.setattr(report_workflow, "missing_jet_caches", all_missing)
    _ = report_run(reference_run)

    assert len(redrawn) == 1
