"""A Gaussian parameter set, and the `config.json` that records a run.

`RunConfig` is the only description of that file: `write_run_config` and
`load_run_config` are the only code that touches it, and everything else works
with the validated object.
"""

from __future__ import annotations

import json
import math
import re
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Literal,
    get_args,
    get_origin,
    override,
)

import msgspec
import numpy as np
from numpy.typing import NDArray

from .constants import EXT_PREC
from .enums import DatasetName, Objective

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any, Final


REQUIRED_KEYS: Final = frozenset(
    (
        "mu_gen",
        "mu_true",
        "sigma_gen",
        "sigma_true",
        "sigma_detector",
    )
)

RUN_CONFIG_FILE: Final = "config.json"


def validate_covariance(matrix: NDArray[EXT_PREC], dim: int, name: str) -> None:
    """Validate an already squared covariance, including full YAML matrices."""
    if matrix.shape != (dim, dim):
        raise ValueError(f"{name} has shape {matrix.shape}, expected {dim = }")
    if not np.allclose(matrix, matrix.T):
        raise ValueError(f"{name} must be symmetric")
    _ = np.linalg.cholesky(matrix)


class _NamedColumns(
    msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True
):
    """A dataset that is described by its observables, in training column order."""

    variables: tuple[Annotated[str, msgspec.Meta(min_length=1)], ...]

    def __post_init__(self) -> None:
        if not self.variables:
            raise ValueError(f"at least one {self._noun} is required")

    _noun: ClassVar[str] = "variable"

    @property
    def dim(self) -> int:
        return len(self.variables)

    @property
    def variable_names(self) -> tuple[str, ...]:
        return self.variables


class JetData(
    _NamedColumns,
    frozen=True,
    kw_only=True,
    forbid_unknown_fields=True,
    tag_field="name",
    tag=DatasetName.jets.value,
):
    """Jet observables in training column order."""

    name: ClassVar[Literal[DatasetName.jets]] = DatasetName.jets
    _noun: ClassVar[str] = "jet variable"


class ArrayData(
    _NamedColumns,
    frozen=True,
    kw_only=True,
    forbid_unknown_fields=True,
    tag_field="name",
    tag=DatasetName.arrays.value,
):
    """A caller's own observables; the events are stored with the run."""

    name: ClassVar[Literal[DatasetName.arrays]] = DatasetName.arrays


class GaussianParams(
    msgspec.Struct,
    frozen=True,
    kw_only=True,
    forbid_unknown_fields=True,
    eq=False,
    tag_field="name",
    tag=DatasetName.gaussian.value,
):
    """Gaussian means and covariances shared by generation and run replay.

    YAML sigmas have already been promoted to covariances. Extended precision
    keeps a parameter such as 0.2 from becoming 0.20000000298 on disk.
    """

    name: ClassVar[Literal[DatasetName.gaussian]] = DatasetName.gaussian
    dim: int
    mu_gen: NDArray[EXT_PREC]
    mu_true: NDArray[EXT_PREC]
    cov_gen: NDArray[EXT_PREC]
    cov_true: NDArray[EXT_PREC]
    cov_detector: NDArray[EXT_PREC]

    __hash__: ClassVar[None] = None

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(f"dim must be at least 1, got {self.dim}")
        for name in ("mu_gen", "mu_true", "cov_gen", "cov_true", "cov_detector"):
            values: NDArray[EXT_PREC] = getattr(self, name)
            if not isinstance(values, np.ndarray) or values.dtype != EXT_PREC:
                raise TypeError(f"{name} must be an extended-precision array")
            if name.startswith("cov_"):
                validate_covariance(values, self.dim, name)
            elif values.ndim != 1:
                raise ValueError(f"{name} must be a vector")
            elif len(values) != self.dim:
                raise ValueError(
                    f"{name} has length {len(values)}, expected dim = {self.dim}"
                )

    @property
    def variable_names(self) -> tuple[str, ...]:
        return tuple(f"dim_{i}" for i in range(self.dim))

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GaussianParams):
            return NotImplemented
        return self.dim == other.dim and all(
            np.array_equal(getattr(self, name), getattr(other, name))
            for name in self.__struct_fields__
            if name != "dim"
        )

    @override
    def __ne__(self, other: object) -> bool:
        return not self == other


type Dataset = JetData | ArrayData | GaussianParams


def mc_sample_count(n_samples: int, mc_ratio: float, /) -> int:
    """How many MC events accompany `n_samples` nature events.

    The one place the product is rounded, so a run, its reload and its baselines
    cannot disagree about the size of the sample.
    """
    if not (math.isfinite(mc_ratio) and mc_ratio > 0):
        raise ValueError(f"mc_ratio must be finite and positive, got {mc_ratio}")
    n_mc: int = round(n_samples * mc_ratio)
    if n_mc < 1:
        raise ValueError(
            f"n_samples={n_samples} with mc_ratio={mc_ratio:g} leaves no MC events"
        )
    return n_mc


type _Positive = Annotated[int, msgspec.Meta(gt=0)]


class RunConfig(
    msgspec.Struct,
    frozen=True,
    kw_only=True,
    forbid_unknown_fields=True,
    omit_defaults=True,
):
    """A run's `config.json`, written by `deconvolve train`.

    Attributes:
        n_samples: How many nature events the run used.
        mc_ratio: MC events per nature event; `n_samples_mc` is the count.
        seed: The resolved weight-init seed, so a run drawn from entropy can still be
            repeated with `--seed`.
        mmd_test: The held-out MMD at `best_epoch`, or `None` if it is not a number.
        best_epoch: Zero-indexed, into the history arrays.
        dataset: What the events are, with their columns in order.
        origins: Which config layer supplied each option. Metadata about the
            run rather than a parameter of it, hence the underscore on disk.
    """

    batch_size: _Positive
    n_samples: _Positive
    mc_ratio: Annotated[float, msgspec.Meta(gt=0)]
    dataset: Dataset
    seed: int
    data_seed: int
    hidden_units: int
    n_layers: int
    n_epochs: int
    n_disc_steps: int
    lr_g: float
    lr_d: float
    lambda_dispersion: float
    objective: Objective
    lambda_gp: float
    mmd_subsample: int
    mmd_sigmas_detector: tuple[float, ...]
    mmd_sigmas_particle: tuple[float, ...]
    mmd_test: float | None
    best_epoch: int
    origins: dict[str, str] | None = msgspec.field(default=None, name="_origin")

    @property
    def dim(self) -> int:
        return self.dataset.dim

    @property
    def n_samples_mc(self) -> int:
        """How many MC events the run used."""
        return mc_sample_count(self.n_samples, self.mc_ratio)

    @property
    def variable_names(self) -> tuple[str, ...]:
        return self.dataset.variable_names


def _encode_array(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise NotImplementedError


def _decode_array(target: type, value: object) -> NDArray[EXT_PREC]:
    """Only Gaussian parameters use arrays in the run schema.

    Validate numeric JSON leaves before NumPy can coerce booleans, strings
    or nulls. GaussianParams checks the shape against the recorded dimension.
    """
    if (
        get_origin(target) is not np.ndarray
        or get_args(target)[1] != np.dtype[EXT_PREC]
    ):
        raise NotImplementedError
    try:
        if isinstance(value, list) and value and isinstance(value[0], list):
            numbers = msgspec.convert(value, type=list[list[float]])
        else:
            numbers = msgspec.convert(value, type=list[float])
    except msgspec.ValidationError as error:
        # Reattach the enclosing JSON field path when the hook returns to msgspec.
        raise ValueError(str(error)) from error
    return np.asarray(numbers, dtype=EXT_PREC)


def convert_config[T: (RunConfig, GaussianParams)](value: object, target: type[T]) -> T:
    """Validate a decoded run or Gaussian parameters from design metadata."""
    return msgspec.convert(value, type=target, dec_hook=_decode_array)


def config_to_builtins(config: RunConfig | GaussianParams) -> dict[str, Any]:
    """Use the same JSON representation for reports and design metadata."""
    result: dict[str, Any] = msgspec.to_builtins(config, enc_hook=_encode_array)
    return result


# `msgspec.json.format` has no way to keep one array inline, and a twelve-name variable
# list costs fourteen lines of a config a person is meant to read.
_VARIABLES_ARRAY: re.Pattern[str] = re.compile(
    pattern=r'("variables": )\[[^\]]*\]', flags=re.DOTALL
)


def _compact_variables(text: str, /) -> str:
    """Re-render the `variables` array of a dumped config on a single line."""

    def _one_line(match: re.Match[str]) -> str:
        names: list[str] = json.loads(s=match.group(0).split(sep=": ", maxsplit=1)[1])
        return match.group(1) + json.dumps(obj=names)

    return _VARIABLES_ARRAY.sub(repl=_one_line, string=text)


def load_run_config(run_dir: Path, /) -> RunConfig:
    """Read and validate a run directory's `config.json`.

    Raises:
        FileNotFoundError: `run_dir` holds no `config.json`.
        ValueError: The file does not describe a valid run. The message names the file
            and the invalid field.
    """
    path: Path = run_dir / RUN_CONFIG_FILE
    try:
        return msgspec.json.decode(
            path.read_bytes(), type=RunConfig, dec_hook=_decode_array
        )
    except msgspec.DecodeError as error:
        raise ValueError(f"{path}: {error}") from error


def write_run_config(run_dir: Path, config: RunConfig, /) -> Path:
    """Write `config` as a run directory's `config.json`, for people to read."""
    path: Path = run_dir / RUN_CONFIG_FILE
    encoded: bytes = msgspec.json.format(
        msgspec.json.encode(config, enc_hook=_encode_array), indent=2
    )
    _ = path.write_text(_compact_variables(encoded.decode()), encoding="utf-8")
    return path
