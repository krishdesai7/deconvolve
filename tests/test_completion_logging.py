from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING

from deconvolve.coretypes import DEFAULT_PURITY_THRESHOLD, STANDARD_PRECISION

from tests._run_config import run_config_dict

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest
    from deconvolve.coretypes import MetricRecord, RunConfig
    from numpy import dtype, float64, ndarray


def _completion_records(
    caplog: pytest.LogCaptureFixture, logger_name: str
) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == logger_name and record.levelno == logging.INFO
    ]


def test_raw_download_records_completion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from deconvolve.data import download
    from rich.progress import Progress

    destination: Path = tmp_path / "sample.npz"

    def fake_urlretrieve(
        _url: str, filename: Path, reporthook: Callable[[int, int, int], object]
    ) -> None:
        assert filename == destination
        _ = reporthook(1, 100, 100)

    monkeypatch.setattr(download.urllib.request, "urlretrieve", fake_urlretrieve)
    progress = Progress(disable=True)
    task_id = progress.add_task(destination.name, total=None)

    with caplog.at_level(logging.INFO, logger="deconvolve.data.download"):
        download._download_file(
            "https://example.test/sample.npz", destination, progress, task_id
        )

    messages = [
        record.getMessage()
        for record in _completion_records(caplog, "deconvolve.data.download")
    ]
    assert any(
        "Downloaded" in message and str(destination) in message for message in messages
    )


def test_evaluation_records_metrics_artifact_completion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import keras
    import numpy as np
    from deconvolve.coretypes import ZXY, Events
    from deconvolve.data import ArrayDataset
    from deconvolve.evaluation import MetricSet, evaluate

    run_dir: Path = tmp_path / "sample-run"
    run_dir.mkdir()
    _ = (run_dir / "config.json").write_text(json.dumps(run_config_dict(dim=1)))
    (run_dir / "artifacts").mkdir()
    (run_dir / "artifacts" / "generator.keras").touch()
    z = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=STANDARD_PRECISION)
    test_data = ZXY(Events(z, z.copy()), np.array([1, 1, 0, 0], dtype=np.ubyte))

    monkeypatch.setattr(keras.saving, "load_model", lambda _path: object())
    monkeypatch.setattr(
        evaluate,
        "load_splits",
        lambda _config, _run_dir: SimpleNamespace(test=ArrayDataset(test_data)),
    )

    # Called by keyword, so the stub has to name its parameter.
    def fake_get_weights(
        model: object, z_gen: object
    ) -> ndarray[tuple[int], dtype[float64]]:
        del model, z_gen
        return np.ones(2)

    monkeypatch.setattr(evaluate, "get_weights", fake_get_weights)
    monkeypatch.setattr(
        evaluate,
        "metrics_per_dim",
        lambda *_args, **_kwargs: MetricSet(
            np.array([1.0]), np.array([0.5]), np.array([0.25])
        ),
    )
    monkeypatch.setattr(evaluate, "render_metrics", lambda *_args, **_kwargs: None)

    with caplog.at_level(logging.INFO, logger="deconvolve.evaluation.evaluate"):
        _ = evaluate.evaluate_run(run_dir, force=False)

    out_path: Path = run_dir / "artifacts" / "metrics.json"
    messages = [
        record.getMessage()
        for record in _completion_records(caplog, "deconvolve.evaluation.evaluate")
    ]
    assert out_path.exists()
    assert any(
        "metrics" in message.lower() and str(out_path) in message
        for message in messages
    )


def test_ibu_records_metric_and_weight_artifact_completion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import numpy as np
    from deconvolve.baselines import ibu

    run_dir: Path = tmp_path / "sample-run"
    run_dir.mkdir()
    _ = (run_dir / "config.json").write_text(
        json.dumps(run_config_dict(n_samples=2, batch_size=1))
    )

    metric_record: MetricRecord = {
        "wasserstein_before": 1.0,
        "wasserstein_after": 0.5,
        "wasserstein_improvement_pct": 50.0,
        "jensenshannon_before": 0.4,
        "jensenshannon_after": 0.2,
        "jensenshannon_improvement_pct": 50.0,
        "triangular_before": 0.3,
        "triangular_after": 0.1,
        "triangular_improvement_pct": 200.0 / 3.0,
    }

    def fake_run_and_evaluate(
        config: RunConfig,
        run_dir: Path,
        purity_threshold: STANDARD_PRECISION,
        n_iterations: int,
    ) -> ibu.IBUResult:
        del config, run_dir, purity_threshold, n_iterations
        return ibu.IBUResult(
            metrics={"detector_mass": metric_record},
            variable_names=("mass", "momentum"),
            weights=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=STANDARD_PRECISION),
            outcomes=(
                ibu.VariableOutcome(
                    variable_name="mass",
                    status="completed",
                    n_bins=2,
                ),
                ibu.VariableOutcome(
                    variable_name="momentum",
                    status="completed",
                    n_bins=2,
                ),
            ),
            joint={},
        )

    monkeypatch.setattr(
        ibu,
        "_run_and_evaluate",
        fake_run_and_evaluate,
    )
    monkeypatch.setattr(ibu, "render_metrics", lambda *_args, **_kwargs: None)

    with caplog.at_level(logging.INFO, logger="deconvolve.baselines.ibu"):
        _ = ibu.evaluate_single(
            run_dir,
            purity_threshold=DEFAULT_PURITY_THRESHOLD,
            force=False,
            n_iterations=10,
        )

    metrics_path: Path = run_dir / "artifacts" / "metrics_ibu.json"
    weights_path: Path = run_dir / "artifacts" / "ibu_weights.npz"
    messages = [
        record.getMessage()
        for record in _completion_records(caplog, "deconvolve.baselines.ibu")
    ]
    assert metrics_path.exists()
    assert weights_path.exists()
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == {
        "detector_mass": metric_record,
        "joint": {},
    }
    with np.load(weights_path) as weights:
        stored: dict[str, object] = {k: weights[k] for k in weights.files}
    assert set(stored) == {"weights_0", "weights_1"}
    np.testing.assert_array_equal(stored["weights_0"], [1.0, 2.0])
    np.testing.assert_array_equal(stored["weights_1"], [3.0, 4.0])
    assert any(
        str(metrics_path) in message and str(weights_path) in message
        for message in messages
    )
