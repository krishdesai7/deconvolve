"""The OmniFold baseline's seams, none of which need TensorFlow to test.

What is worth testing here is not OmniFold --- that is a third-party package
under comparison, and running it would pull ~3.5GB of CUDA wheels into CI. What
is worth testing is the quarantine: that the worker stays unimportable, that the
host half talks to it over the contract it claims, and that the one silent
failure mode this baseline has is reported rather than swallowed.

Host tests substitute a stub worker via the `unfold` override. The timing probe
runs the worker in a separate process with stubbed ML dependencies.
"""

from __future__ import annotations

import ast
import json
import logging
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import tomllib
from typing import TYPE_CHECKING

import numpy as np
import pytest
from deconvolve.baselines import _shared as shared
from deconvolve.baselines import omnifold_host
from deconvolve.coretypes import STANDARD_PRECISION, ZXY, DatasetSplits, Events
from deconvolve.data import ArrayDataset
from deconvolve.instrumentation import timing

from tests._run_config import run_config_dict

if TYPE_CHECKING:
    from pathlib import Path

    from deconvolve.coretypes import EventArray


def _split(z: list[list[float]], x: list[list[float]], y: list[int]) -> ArrayDataset:
    return ArrayDataset(
        ZXY(
            Events(
                np.asarray(z, dtype=STANDARD_PRECISION),
                np.asarray(x, dtype=STANDARD_PRECISION),
            ),
            np.asarray(y, dtype=np.ubyte),
        ),
        batch_size=8,
    )


def _splits() -> DatasetSplits:
    """Two-dimensional synthetic splits, balanced so `partition` succeeds.

    Built here rather than generated, for the reason `test_ibu.py` does the
    same: `load_splits` would reach the dataset cache, and what these tests are
    about is the subprocess seam, not data loading.
    """
    return DatasetSplits(
        train=_split(
            [[0.2, 0.3], [0.4, 0.5], [1.2, 1.3], [1.4, 1.5]],
            [[-1.0, 0.1], [0.5, 0.6], [1.1, 1.2], [3.0, 3.1]],
            [0, 1, 0, 1],
        ),
        val=_split([[0.6, 0.7], [1.6, 1.7]], [[0.7, 0.8], [1.7, 1.8]], [0, 1]),
        test=_split(
            [[0.8, 0.9], [1.8, 1.9], [0.9, 1.0], [1.9, 2.0]],
            [[0.9, 1.0], [2.5, 2.6], [0.8, 0.9], [2.2, 2.3]],
            [0, 0, 1, 1],
        ),
    )


# A stand-in for `_omnifold_worker.py`: same argv contract, same output keys, no
# TensorFlow. It returns a weight vector keyed to the input length so a test can
# tell a real round trip from a coincidence.
STUB_WORKER: str = """
import sys
import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as payload:
    z_target = payload["z_target"]
    weights = np.linspace(0.5, 1.5, len(z_target)).astype(np.single)
    weights = weights / weights.mean()
    np.savez(
        sys.argv[2],
        weights=weights,
        device=np.array("{device}"),
        init_seconds=np.array(1.5, dtype=np.single),
        unfold_seconds=np.array(30.25, dtype=np.single),
        reweight_seconds=np.array(0.5, dtype=np.single),
    )
"""


@pytest.fixture
def stub_worker(tmp_path: Path) -> Path:
    path: Path = tmp_path / "stub_worker.py"
    _ = path.write_text(
        STUB_WORKER.format(device="/physical_device:GPU:0"), encoding="utf-8"
    )
    return path


class TestQuarantine:
    """The properties that keep TensorFlow out of this interpreter."""

    def test_the_worker_is_not_imported_by_the_package(self) -> None:
        """Importing `deconvolve` must not pull the worker in.

        If it ever is imported, its module-level `KERAS_BACKEND=tensorflow` would
        race the package's `jax` pin and the failure would surface somewhere
        unrelated.
        """
        assert "deconvolve.baselines._omnifold_worker" not in sys.modules

    def test_tensorflow_is_not_importable(self) -> None:
        """The project environment must not contain TensorFlow at all.

        This is the invariant the subprocess exists to preserve, and it is
        cheap enough to assert directly.
        """
        with pytest.raises(ImportError):
            _ = __import__("tensorflow")

    def test_the_worker_declares_a_bounded_python_range(self) -> None:
        """The PEP 723 header is the quarantine; assert it is intact.

        Without the upper bound uv may resolve the worker onto 3.15, where
        TensorFlow has no wheels, and the failure would be a resolution error
        far from this file.
        """
        with omnifold_host.worker_script() as script:
            header: str = script.read_text()
        assert "# /// script" in header
        assert 'requires-python = ">=3.12,<3.15"' in header
        assert "omnifold" in header
        assert "tensorflow" in header

    def test_the_packaged_worker_is_reachable(self) -> None:
        """`importlib.resources` must find the worker in an installed package."""
        with omnifold_host.worker_script() as script:
            assert script.is_file()
            assert script.name == "_omnifold_worker.py"

    def test_the_lock_ships_beside_the_worker(self) -> None:
        """`uv run --locked` looks for it there and refuses to run without it."""
        with omnifold_host.worker_script() as script:
            assert script.with_name(f"{script.name}.lock").is_file()

    @pytest.mark.parametrize("package", ["h5py", "tensorflow"])
    @pytest.mark.parametrize("tag", ["cp312", "cp313", "cp314"])
    def test_the_lock_has_wheels_for_every_supported_python(
        self, package: str, tag: str
    ) -> None:
        """TensorFlow's `h5py` requirement differs by wheel, and a lock reads one.

        Without the header's overrides the lock holds only an `h5py` that has no
        3.14 wheel, so the worker would need HDF5 to build it from source.
        """
        with omnifold_host.worker_script() as script:
            lock = tomllib.loads(
                script.with_name(f"{script.name}.lock").read_text(encoding="utf-8")
            )
        urls: list[str] = [
            wheel["url"]
            for entry in lock["package"]
            if entry["name"] == package
            for wheel in entry["wheels"]
        ]
        for platform in ("macosx", "manylinux"):
            assert any(f"-{tag}-" in url and platform in url for url in urls)

    def test_the_worker_compiles_under_this_interpreter(self) -> None:
        """Syntax-only check, without importing it.

        The worker's range starts at the project's 3.12 floor, so ruff's inferred
        target is right for it. Running the suite on 3.12 is what catches newer
        syntax, such as PEP 758's unparenthesized `except A, B:`.
        """
        with omnifold_host.worker_script() as script:
            _ = compile(script.read_text(), str(script), "exec")


class TestInvocation:
    def test_the_worker_is_run_locked(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Otherwise uv rewrites a stale lock and changes the baseline silently."""
        commands: list[list[str]] = []

        def fake_run(
            command: list[str], **_: object
        ) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, "", "")

        monkeypatch.setattr(omnifold_host.subprocess, "run", fake_run)
        omnifold_host._invoke(tmp_path / "w.py", tmp_path / "in", tmp_path / "out")
        assert "--locked" in commands[0]


class TestUnfold:
    """The host half's side of the `.npz` contract."""

    def test_it_returns_the_workers_weights(
        self, stub_worker: Path, tmp_path: Path
    ) -> None:
        z_target: EventArray = np.linspace(
            0.0, 1.0, 32, dtype=STANDARD_PRECISION
        ).reshape(16, 2)
        weights: EventArray = omnifold_host.unfold(
            x_data=np.zeros((8, 2), dtype=STANDARD_PRECISION),
            x_sim=np.zeros((8, 2), dtype=STANDARD_PRECISION),
            z_gen=np.zeros((8, 2), dtype=STANDARD_PRECISION),
            z_target=z_target,
            out_dir=tmp_path / "artifacts",
            n_iterations=omnifold_host.DEFAULT_N_ITERATIONS,
            n_epochs=omnifold_host.DEFAULT_N_EPOCHS,
            batch_size=omnifold_host.DEFAULT_BATCH_SIZE,
            worker=stub_worker,
        )
        assert weights.shape == (16,)
        # The stub normalizes to mean one, as the real worker does.
        assert float(np.mean(weights)) == pytest.approx(1.0, abs=1e-6)

    def test_it_passes_the_knobs_through(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """`niter`, `epochs` and `batch_size` must survive the npz round trip."""
        echo: Path = tmp_path / "echo_worker.py"
        _ = echo.write_text(
            "import sys\n"
            "import numpy as np\n"
            "with np.load(sys.argv[1], allow_pickle=False) as p:\n"
            "    np.savez(\n"
            "        sys.argv[2],\n"
            "        weights=np.ones(len(p['z_target']), dtype=np.single),\n"
            "        device=np.array(str(int(p['niter'])) + '/' +\n"
            "                        str(int(p['epochs'])) + '/' +\n"
            "                        str(int(p['batch_size'])) + ' GPU'),\n"
            "    )\n",
            encoding="utf-8",
        )
        # The device is reported at INFO, which the logger's effective level
        # discards before any handler runs -- hence `at_level`, not a bare handler.
        with caplog.at_level(logging.INFO, logger=omnifold_host.logger.name):
            _ = omnifold_host.unfold(
                x_data=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                x_sim=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                z_gen=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                z_target=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                out_dir=tmp_path / "artifacts",
                n_iterations=7,
                n_epochs=11,
                batch_size=64,
                worker=echo,
            )

        assert "7/11/64" in caplog.text

    def test_the_worker_does_not_inherit_ld_library_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A system CUDA on that path can shadow TensorFlow's own libraries.

        The rest of the environment must still arrive: uv needs `PATH` and its
        cache settings.
        """
        seen: list[dict[str, str]] = []

        def _record(
            command: list[str], *, env: dict[str, str], **_kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            seen.append(env)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/cuda-13.2/lib64")
        monkeypatch.setenv("DECONVOLVE_TEST_SENTINEL", "kept")
        monkeypatch.setattr(subprocess, "run", _record)
        omnifold_host._invoke(tmp_path / "w.py", tmp_path / "in", tmp_path / "out")

        assert len(seen) == 1
        assert "LD_LIBRARY_PATH" not in seen[0]
        assert seen[0]["DECONVOLVE_TEST_SENTINEL"] == "kept"

    def test_a_failing_worker_raises_with_its_stderr(self, tmp_path: Path) -> None:
        """A worker crash must surface the reason, not just an exit code."""
        broken: Path = tmp_path / "broken_worker.py"
        _ = broken.write_text(
            "import sys\nprint('the CUDA thing went wrong', file=sys.stderr)\n"
            "raise SystemExit(3)\n",
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="the CUDA thing went wrong"):
            _ = omnifold_host.unfold(
                x_data=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                x_sim=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                z_gen=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                z_target=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                out_dir=tmp_path / "artifacts",
                n_iterations=omnifold_host.DEFAULT_N_ITERATIONS,
                n_epochs=omnifold_host.DEFAULT_N_EPOCHS,
                batch_size=omnifold_host.DEFAULT_BATCH_SIZE,
                worker=broken,
            )

    def test_a_missing_uv_says_so(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`uv` absent is an install problem and must read as one."""

        def _no_uv(*_args: object, **_kwargs: object) -> object:
            raise FileNotFoundError(2, "No such file or directory: 'uv'")

        monkeypatch.setattr(subprocess, "run", _no_uv)
        with pytest.raises(RuntimeError, match="uv` was not found on PATH"):
            _ = omnifold_host.unfold(
                x_data=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                x_sim=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                z_gen=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                z_target=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                out_dir=tmp_path / "artifacts",
                n_iterations=omnifold_host.DEFAULT_N_ITERATIONS,
                n_epochs=omnifold_host.DEFAULT_N_EPOCHS,
                batch_size=omnifold_host.DEFAULT_BATCH_SIZE,
            )


class TestCpuFallbackIsReported:
    """The one silent failure this baseline has.

    TensorFlow that cannot load its CUDA libraries runs on the CPU and raises
    nothing, so without this warning such a run would look like a successful,
    very slow baseline. Asserted at the `_warn_if_on_cpu` seam rather than end to end
    because the condition is a string from the worker either way.
    """

    def test_a_cpu_device_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger=omnifold_host.logger.name):
            omnifold_host._warn_if_on_cpu("/physical_device:CPU:0")
        assert any(r.levelno == logging.WARNING for r in caplog.records)
        assert "_tf_probe_worker.py" in caplog.text

    def test_a_gpu_device_does_not_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO, logger=omnifold_host.logger.name):
            omnifold_host._warn_if_on_cpu("/physical_device:GPU:0")
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_an_unknown_device_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        """Absent information is treated as the bad case, not the good one."""
        with caplog.at_level(logging.WARNING, logger=omnifold_host.logger.name):
            omnifold_host._warn_if_on_cpu("unknown")
        assert any(r.levelno == logging.WARNING for r in caplog.records)


class TestEvaluateSingle:
    """The artifact layout, which `deconvolve report` reads positionally."""

    def test_it_writes_into_artifacts_and_caches(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_dir: Path = tmp_path / "run"
        run_dir.mkdir()
        dim: int = 2
        n: int = 8
        _ = (run_dir / "config.json").write_text(
            json.dumps(run_config_dict(dim=dim, n_samples=n, batch_size=8))
        )

        monkeypatch.setattr(shared, "load_splits", lambda **_kwargs: _splits())

        def _stub_unfold(**kwargs: object) -> EventArray:
            target = kwargs["z_target"]
            assert isinstance(target, np.ndarray)
            return np.ones(len(target), dtype=STANDARD_PRECISION)

        monkeypatch.setattr(omnifold_host, "unfold", _stub_unfold)
        metrics = omnifold_host.evaluate_single(
            run_dir,
            force=False,
            n_iterations=omnifold_host.DEFAULT_N_ITERATIONS,
            n_epochs=omnifold_host.DEFAULT_N_EPOCHS,
            batch_size=omnifold_host.DEFAULT_BATCH_SIZE,
        )

        artifacts: Path = run_dir / "artifacts"
        assert (artifacts / "metrics_omnifold.json").is_file()
        assert (artifacts / "omnifold_weights.npz").is_file()
        # The reload pass in `workflows.train` reads the array back by this name;
        # a positional `np.savez` would store it as `arr_0` instead.
        with np.load(artifacts / "omnifold_weights.npz", allow_pickle=False) as saved:
            assert saved.files == ["weights"]
        # In order, as `evaluate_run` and IBU write them.
        assert list(metrics) == [
            f"{level}_dim_{i}" for level in ("detector", "particle") for i in range(dim)
        ] + ["joint"]
        assert set(metrics["joint"]) == {"detector", "particle"}

        # A second call must not re-run the unfolding.
        def _explode(**_kwargs: object) -> EventArray:
            raise AssertionError("evaluate_single did not use the cached metrics")

        monkeypatch.setattr(omnifold_host, "unfold", _explode)
        again = omnifold_host.evaluate_single(
            run_dir,
            force=False,
            n_iterations=omnifold_host.DEFAULT_N_ITERATIONS,
            n_epochs=omnifold_host.DEFAULT_N_EPOCHS,
            batch_size=omnifold_host.DEFAULT_BATCH_SIZE,
        )
        assert again == metrics


class TestNothingShadowsTheWorkersImports:
    """No module beside the worker may share a name with one it imports.

    A script's own directory goes on `sys.path[0]`, so a sibling called
    `omnifold.py` would be imported in place of the installed `omnifold`. The
    host half had that name once, and is `omnifold_host.py` because of it.
    """

    def test_no_sibling_has_the_name_of_an_import(self) -> None:
        with omnifold_host.worker_script() as script:
            tree: ast.Module = ast.parse(script.read_text())
            siblings: set[str] = {
                path.stem if path.is_file() else path.name
                for path in script.parent.iterdir()
            }
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name.partition(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.partition(".")[0])

        assert "omnifold" in imported
        assert not imported & siblings


class TestWorkerTimings:
    """The worker's breakdown, folded into this run's timing tree.

    OmniFold has no timing of its own, so the worker measures its three stages
    and wraps `RunStep1`/`RunStep2` for a per-iteration split. Those numbers
    arrive as `.npz` entries with no block here to wrap, which is what
    `timing.record` is for.
    """

    TIMED_WORKER: str = (
        "import sys\n"
        "import numpy as np\n"
        "with np.load(sys.argv[1], allow_pickle=False) as p:\n"
        "    np.savez(\n"
        "        sys.argv[2],\n"
        "        weights=np.ones(len(p['z_target']), dtype=np.single),\n"
        "        device=np.array('/physical_device:GPU:0'),\n"
        "        init_seconds=np.array(12.5, dtype=np.single),\n"
        "        unfold_seconds=np.array(2400.0, dtype=np.single),\n"
        "        reweight_seconds=np.array(3.25, dtype=np.single),\n"
        "        step1_seconds=np.array([400.0, 402.0], dtype=np.single),\n"
        "        step2_seconds=np.array([395.0, 401.0], dtype=np.single),\n"
        "    )\n"
    )

    def _run(self, tmp_path: Path) -> list[timing.Phase]:
        worker = tmp_path / "timed_worker.py"
        _ = worker.write_text(self.TIMED_WORKER)
        timing.enable(True)
        try:
            with timing.phase("omnifold"):
                _ = omnifold_host.unfold(
                    x_data=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                    x_sim=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                    z_gen=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                    z_target=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                    out_dir=tmp_path / "artifacts",
                    n_iterations=omnifold_host.DEFAULT_N_ITERATIONS,
                    n_epochs=omnifold_host.DEFAULT_N_EPOCHS,
                    batch_size=omnifold_host.DEFAULT_BATCH_SIZE,
                    worker=worker,
                )
            return list(timing.phases())
        finally:
            timing.enable(False)

    def test_the_three_stages_are_recorded(self, tmp_path: Path) -> None:
        names = [p.name for p in self._run(tmp_path)]

        assert "init" in names
        assert "unfold" in names
        assert "reweight" in names

    def test_the_iteration_split_is_recorded(self, tmp_path: Path) -> None:
        """Step 1 and step 2 are not symmetric, so a single total hides which
        half a long run spent its time in."""
        names = [p.name for p in self._run(tmp_path)]

        assert "iter1_step1" in names
        assert "iter2_step2" in names

    def test_the_iteration_rows_follow_unfold(self, tmp_path: Path) -> None:
        """They are `unfold`'s breakdown and the table is read in order."""
        names = [p.name for p in self._run(tmp_path)]

        assert names.index("unfold") < names.index("iter1_step1")
        assert names.index("iter2_step2") < names.index("reweight")

    def test_the_worker_phases_nest_under_the_open_phase(self, tmp_path: Path) -> None:
        """Depth 1, so `total_seconds` -- which sums depth 0 -- is unaffected."""
        phases = {p.name: p for p in self._run(tmp_path)}

        assert phases["unfold"].depth == 1
        assert phases["iter1_step1"].depth == 1

    def test_a_worker_reporting_no_timings_is_fine(
        self, tmp_path: Path, stub_worker: Path
    ) -> None:
        """A worker whose OmniFold no longer exposes the steps still works.

        The wrapping is guarded, so a rename inside OmniFold costs the
        breakdown and not the baseline.
        """
        timing.enable(True)
        try:
            with timing.phase("omnifold"):
                _ = omnifold_host.unfold(
                    x_data=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                    x_sim=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                    z_gen=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                    z_target=np.zeros((4, 1), dtype=STANDARD_PRECISION),
                    out_dir=tmp_path / "artifacts",
                    n_iterations=omnifold_host.DEFAULT_N_ITERATIONS,
                    n_epochs=omnifold_host.DEFAULT_N_EPOCHS,
                    batch_size=omnifold_host.DEFAULT_BATCH_SIZE,
                    worker=stub_worker,
                )
            names = [p.name for p in timing.phases()]
        finally:
            timing.enable(False)

        assert not [n for n in names if n.startswith("iter")]
        assert "init" in names  # the stub does report the three totals


def test_worker_times_nested_steps_in_an_isolated_process(tmp_path: Path) -> None:
    """Exercise the real worker's wrappers without loading either ML backend."""
    probe = """
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

for module in ("keras", "tensorflow", "omnifold", "omnifold.net"):
    sys.modules[module] = MagicMock()
worker = runpy.run_path(sys.argv[1])
unfold = SimpleNamespace(step=lambda i: 1 / i)
steps = worker["_time_step"](unfold, "step", 3)
ticks = (0, 100_000_000, 350_000_000, 400_000_000, 900_000_000, 2_000_000_000)
with patch("time.perf_counter_ns", side_effect=ticks):
    with worker["_measure"]() as phase:
        assert unfold.step(1) == 1
        try:
            unfold.step(0)
        except ZeroDivisionError:
            pass
        else:
            raise AssertionError("step exception swallowed")

assert phase.shape == () and phase.dtype == np.single and phase == 2
np.testing.assert_array_equal(steps, np.array([0.5, 0.25, np.nan], dtype=np.single),
                              strict=True)

# Exercise the actual archive boundary with double-precision event data.
out = Path(sys.argv[2])
events = np.ones((3, 1), dtype=np.double)
model = worker["MultiFold"].return_value
model.Unfold.side_effect = lambda: (model.RunStep1(0), model.RunStep2(0))
model.reweight.return_value = events
worker["tf"].__version__ = "stub"
worker["tf"].config.list_physical_devices.return_value = []
worker["run"](dict(x_data=events, x_sim=events, z_gen=events, z_target=events,
                   out_dir=str(out.parent), niter=1, epochs=1, batch_size=1), out)
"""
    with omnifold_host.worker_script() as script:
        _ = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [sys.executable, "-c", probe, str(script), str(tmp_path / "result.npz")],
            check=True,
        )
    with np.load(tmp_path / "result.npz", allow_pickle=False) as result:
        assert result["weights"].dtype == np.double
        for key in ("init_seconds", "unfold_seconds", "reweight_seconds"):
            assert result[key].dtype == np.single
            assert result[key].shape == ()
        for key in ("step1_seconds", "step2_seconds"):
            assert result[key].dtype == np.single
            assert result[key].shape == (1,)
            assert np.isfinite(result[key]).all()
