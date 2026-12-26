"""`config.json`: what is accepted, what is refused, and what is written."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import msgspec
import numpy as np
import pytest
from deconvolve.coretypes import (
    DatasetName,
    GaussianParams,
    Objective,
    RunConfig,
    load_run_config,
    mc_sample_count,
    write_run_config,
)
from deconvolve.data import gaussian_config_from_params

from tests._run_config import run_config_dict

if TYPE_CHECKING:
    from pathlib import Path


def _load(run_dir: Path, config: object) -> RunConfig:
    _ = (run_dir / "config.json").write_text(json.dumps(config))
    return load_run_config(run_dir)


class TestLoading:
    def test_values_arrive_typed(self, tmp_path: Path) -> None:
        config = _load(tmp_path, run_config_dict(data_seed=7, objective="wasserstein"))

        assert config.dataset is DatasetName.gaussian
        assert config.objective is Objective.wasserstein
        assert config.data_seed == 7
        assert config.variable_names == ("dim_0", "dim_1")

    def test_a_jet_run_names_its_variables_in_the_recorded_order(
        self, tmp_path: Path
    ) -> None:
        raw = run_config_dict(dataset="jets", variables=["w", "m"])

        assert _load(tmp_path, raw).variable_names == ("w", "m")

    @pytest.mark.parametrize(
        "field", sorted(run_config_dict().keys() - {"gaussian_params"})
    )
    def test_every_setting_is_required(self, tmp_path: Path, field: str) -> None:
        """A default would describe a run that may not be the one on disk."""
        raw = run_config_dict()
        del raw[field]

        with pytest.raises(ValueError, match=rf"config\.json.*`{field}`"):
            _ = _load(tmp_path, raw)

    @pytest.mark.parametrize("field", ["dim", "n_samples", "mc_ratio", "batch_size"])
    def test_sizes_must_be_positive(self, tmp_path: Path, field: str) -> None:
        raw = run_config_dict() | {field: 0}

        with pytest.raises(ValueError, match=rf"\$\.{field}"):
            _ = _load(tmp_path, raw)

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"data_seed": "seven"}, r"\$\.data_seed"),
            ({"dataset": "other"}, r"\$\.dataset"),
            ({"learning_rate": 1e-4}, "unknown field `learning_rate`"),
            ({"dataset": "jets", "variables": ["m", 4]}, r"\$\.variables"),
            ({"dataset": "jets", "variables": ["m", ""]}, r"\$\.variables"),
            ({"dataset": "jets", "variables": ["m"]}, "1 columns, but dim is 2"),
            ({"dataset": "jets", "variables": None}, "`variables`"),
            ({"variables": ["dim_0", "dim_1"]}, "`variables`"),
            ({"gaussian_params": None}, "`gaussian_params`"),
        ],
    )
    def test_an_invalid_config_names_the_problem(
        self, tmp_path: Path, overrides: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            _ = _load(tmp_path, run_config_dict(**overrides))

    def test_a_config_must_be_an_object(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="object"):
            _ = _load(tmp_path, ["not", "a", "mapping"])

    def test_the_old_gaussian_format_is_refused(self, tmp_path: Path) -> None:
        params = run_config_dict()["gaussian_params"]
        params["sigma_gen"] = params.pop("cov_gen")

        with pytest.raises(ValueError, match="gaussian_params"):
            _ = _load(tmp_path, run_config_dict(gaussian_params=params))


class TestWriting:
    @pytest.mark.parametrize("dataset", ["gaussian", "jets"])
    def test_a_written_config_reads_back_equal(
        self, tmp_path: Path, dataset: str
    ) -> None:
        config = msgspec.convert(
            run_config_dict(dataset=dataset, _origin={"seed": "default"}),
            type=RunConfig,
        )

        _ = write_run_config(tmp_path, config)

        assert load_run_config(tmp_path) == config
        assert '"_origin": {' in (tmp_path / "config.json").read_text()

    def test_the_variable_list_takes_one_line(self, tmp_path: Path) -> None:
        """Twelve one-line strings should not cost twelve lines of a config file."""
        raw = run_config_dict(dataset="jets", dim=3, variables=["m", "M", "w"])

        path = write_run_config(tmp_path, msgspec.convert(raw, type=RunConfig))

        assert '"variables": ["m", "M", "w"]' in path.read_text()
        assert json.loads(path.read_text()) == raw

    def test_what_does_not_apply_is_left_out(self, tmp_path: Path) -> None:
        path = write_run_config(
            tmp_path, msgspec.convert(run_config_dict(), type=RunConfig)
        )

        assert json.loads(path.read_text()).keys().isdisjoint({"variables", "_origin"})

    def test_an_mmd_that_is_not_a_number_is_written_as_null(
        self, tmp_path: Path
    ) -> None:
        """`NaN` is not JSON, and no strict reader accepts it."""
        config = msgspec.structs.replace(
            msgspec.convert(run_config_dict(), type=RunConfig), mmd_test=float("nan")
        )

        path = write_run_config(tmp_path, config)

        assert json.loads(path.read_text())["mmd_test"] is None
        assert load_run_config(tmp_path).mmd_test is None


class TestGaussianParams:
    @staticmethod
    def _params(**overrides: Any) -> GaussianParams:
        raw: dict[str, Any] = {
            "dim": 2,
            "mu_gen": [0.0, 1.0],
            "mu_true": [0.2, 0.8],
            "cov_gen": [[1.0, 0.5], [0.5, 2.25]],
            "cov_true": [[0.81, -0.5], [-0.5, 1.69]],
            "cov_detector": [[0.25, 0.0], [0.0, 0.64]],
        }
        return msgspec.convert(raw | overrides, type=GaussianParams)

    def test_covariances_are_used_as_written(self) -> None:
        """Squaring them again would quietly change the regenerated dataset."""
        config = gaussian_config_from_params(self._params())

        np.testing.assert_array_equal(config.cov_gen, [[1.0, 0.5], [0.5, 2.25]])
        np.testing.assert_array_equal(config.mu_true, [0.2, 0.8])

    def test_it_round_trips(self) -> None:
        params = self._params()

        assert gaussian_config_from_params(params).to_params() == params

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"mu_gen": [0.0]}, "mu_gen has length 1"),
            ({"cov_gen": [[1.0]]}, "2"),
            ({"cov_true": [[1.0, 2.0], [2.0, 1.0]]}, "positive"),
        ],
    )
    def test_an_impossible_gaussian_is_refused(
        self, overrides: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            _ = gaussian_config_from_params(self._params(**overrides))


@pytest.mark.parametrize(
    ("n", "ratio", "expected"),
    [
        (100, 1.0, 100),
        (100_000, 5.0, 500_000),
        (300, 1.5, 450),
        (100, 0.25, 25),
        (3, 1 / 3, 1),
    ],
)
def test_the_mc_count_is_the_rounded_product(
    n: int, ratio: float, expected: int
) -> None:
    assert mc_sample_count(n, ratio) == expected


@pytest.mark.parametrize("ratio", [0.0, -1.0, float("nan"), float("inf")])
def test_a_ratio_that_is_not_finite_and_positive_is_refused(ratio: float) -> None:
    with pytest.raises(ValueError, match="mc_ratio must be finite and positive"):
        _ = mc_sample_count(100, ratio)


def test_a_ratio_that_leaves_no_mc_is_refused() -> None:
    with pytest.raises(ValueError, match="no MC events"):
        _ = mc_sample_count(10, 0.01)


def test_a_run_knows_its_mc_count(tmp_path: Path) -> None:
    config = _load(tmp_path, run_config_dict(n_samples=400, mc_ratio=2.5))
    assert config.n_samples_mc == 1000
