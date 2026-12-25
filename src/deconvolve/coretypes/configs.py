"""A Gaussian parameter set, and the `config.json` that records a run.

`RunConfig` is the only description of that file: `write_run_config` and
`load_run_config` are the only code that touches it, and everything else works
with the validated object.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Annotated, ClassVar, get_args, get_origin, override

import msgspec
import numpy as np
from numpy.typing import NDArray

from .constants import EXTENDED_PRECISION
from .enums import DatasetName, Objective

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any, Final, LiteralString


REQUIRED_KEYS: Final[frozenset[LiteralString]] = frozenset(
    (
        "mu_gen",
        "mu_true",
        "sigma_gen",
        "sigma_true",
        "sigma_detector",
    )
)

RUN_CONFIG_FILE: Final[LiteralString] = "config.json"


def validate_covariance(
    matrix: NDArray[EXTENDED_PRECISION], dim: int, name: str
) -> None:
    """Validate an already squared covariance, including full YAML matrices."""
    if matrix.shape != (dim, dim):
        raise ValueError(f"{name} has shape {matrix.shape}, expected {dim = }")
    if not np.allclose(matrix, matrix.T):
        raise ValueError(f"{name} must be symmetric")
    _ = np.linalg.cholesky(matrix)


class GaussianParams(
    msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, eq=False
):
    """Gaussian means and covariances shared by generation and run replay.

    YAML sigmas have already been promoted to covariances. Extended precision
    keeps a parameter such as 0.2 from becoming 0.20000000298 on disk.
    """

    dim: int
    mu_gen: NDArray[EXTENDED_PRECISION]
    mu_true: NDArray[EXTENDED_PRECISION]
    cov_gen: NDArray[EXTENDED_PRECISION]
    cov_true: NDArray[EXTENDED_PRECISION]
    cov_detector: NDArray[EXTENDED_PRECISION]

    __hash__: ClassVar[None] = None

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(f"dim must be at least 1, got {self.dim}")
        for name in ("mu_gen", "mu_true", "cov_gen", "cov_true", "cov_detector"):
            values: NDArray[EXTENDED_PRECISION] = getattr(self, name)
            if not isinstance(values, np.ndarray) or values.dtype != EXTENDED_PRECISION:
                raise TypeError(f"{name} must be an extended-precision array")
            if name.startswith("cov_"):
                validate_covariance(values, self.dim, name)
            elif values.ndim != 1:
                raise ValueError(f"{name} must be a vector")
            elif len(values) != self.dim:
                raise ValueError(
                    f"{name} has length {len(values)}, expected dim = {self.dim}"
                )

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


_Positive = Annotated[int, msgspec.Meta(gt=0)]


class RunConfig(
    msgspec.Struct,
    frozen=True,
    kw_only=True,
    forbid_unknown_fields=True,
    omit_defaults=True,
):
    """A run's `config.json`: every setting that distinguishes it from another.

    `deconvolve train` writes this file and nobody else does, so a field has no
    default unless it can legitimately not apply. A missing key means the file
    is not one this version wrote, and guessing its value would silently
    describe a different run.

    Attributes:
        seed: The resolved weight-init seed, so a run drawn from entropy can
            still be repeated with `--seed`.
        mmd_test: The held-out MMD at `best_epoch`, or `None` if it is not a
            number.
        best_epoch: Zero-indexed, into the history arrays.
        gaussian_params: Present exactly when `dataset` is Gaussian.
        variables: The jet observables in column order. Present exactly when
            `dataset` is jets.
        origins: Which config layer supplied each option. Metadata about the
            run rather than a parameter of it, hence the underscore on disk.
    """

    batch_size: _Positive
    n_samples: _Positive
    dim: _Positive
    dataset: DatasetName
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
    gaussian_params: GaussianParams | None = None
    variables: tuple[Annotated[str, msgspec.Meta(min_length=1)], ...] | None = None
    origins: dict[str, str] | None = msgspec.field(default=None, name="_origin")

    def __post_init__(self) -> None:
        is_jets: bool = self.dataset == DatasetName.jets
        if (self.variables is not None) != is_jets:
            raise ValueError("`variables` must be given for jets, and only for jets")
        if (self.gaussian_params is not None) == is_jets:
            raise ValueError(
                "`gaussian_params` must be given for a Gaussian dataset, and only then"
            )
        described: int = len(self.variable_names)
        if self.gaussian_params is not None:
            described = self.gaussian_params.dim
        if described != self.dim:
            raise ValueError(
                f"the dataset describes {described} columns, but dim is {self.dim}"
            )

    @property
    def variable_names(self) -> tuple[str, ...]:
        """The observables' names, one per column."""
        if self.variables is not None:
            return self.variables
        return tuple(f"dim_{i}" for i in range(self.dim))

    def require_gaussian_params(self) -> GaussianParams:
        """`gaussian_params`, for a caller that has checked `dataset`."""
        if self.gaussian_params is None:
            raise ValueError(f"a {self.dataset} run has no gaussian_params")
        return self.gaussian_params


def _encode_array(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise NotImplementedError


def _decode_array(target: type, value: object) -> NDArray[EXTENDED_PRECISION]:
    """Only Gaussian parameters use arrays in the run schema.

    Validate numeric JSON leaves before NumPy can coerce booleans, strings
    or nulls. GaussianParams checks the shape against the recorded dimension.
    """
    if (
        get_origin(target) is not np.ndarray
        or get_args(target)[1] != np.dtype[EXTENDED_PRECISION]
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
    return np.asarray(numbers, dtype=EXTENDED_PRECISION)


def convert_config[T: (RunConfig, GaussianParams)](value: object, target: type[T]) -> T:
    """Validate a decoded run or Gaussian parameters from design metadata."""
    return msgspec.convert(value, type=target, dec_hook=_decode_array)


def config_to_builtins(config: RunConfig | GaussianParams) -> dict[str, Any]:
    """Use the same JSON representation for reports and design metadata."""
    result: dict[str, Any] = msgspec.to_builtins(config, enc_hook=_encode_array)
    return result


# `msgspec.json.format` has no way to keep one array inline, and a twelve-name
# variable list costs fourteen lines of a config a person is meant to read.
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
        ValueError: The file does not describe a run this version could have
            written. The message names the file and the offending field.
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
