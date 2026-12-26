"""A Gaussian parameter set, and the `config.json` that records a run.

`RunConfig` is the only description of that file: `write_run_config` and
`load_run_config` are the only code that touches it, and everything else works
with the validated object.
"""

from __future__ import annotations

import json
import math
import re
from typing import TYPE_CHECKING, Annotated, NamedTuple

import msgspec

from .enums import DatasetName, Objective

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Final, LiteralString

    from numpy.typing import NDArray

    from .constants import EXTENDED_PRECISION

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


class GaussianParams(
    msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True
):
    """A `GaussianConfig` as JSON holds it: nested lists in place of arrays.

    The `cov_*` are covariances, already squared, unlike the `sigma_*` of the
    YAML file a user writes.
    """

    dim: int
    mu_gen: list[float]
    mu_true: list[float]
    cov_gen: list[list[float]]
    cov_true: list[list[float]]
    cov_detector: list[list[float]]


class GaussianConfig(NamedTuple):
    """A Gaussian parameter set as arrays.

    `EXTENDED_PRECISION`, because `to_params` writes these to `config.json`:
    narrowed, a mean of 0.2 would be recorded as 0.20000000298.
    """

    dim: int
    mu_gen: NDArray[EXTENDED_PRECISION]
    mu_true: NDArray[EXTENDED_PRECISION]
    cov_gen: NDArray[EXTENDED_PRECISION]
    cov_true: NDArray[EXTENDED_PRECISION]
    cov_detector: NDArray[EXTENDED_PRECISION]

    def to_params(self) -> GaussianParams:
        """The JSON form; `data.gaussian_config_from_params` is the inverse."""
        return GaussianParams(
            dim=self.dim,
            mu_gen=self.mu_gen.tolist(),
            mu_true=self.mu_true.tolist(),
            cov_gen=self.cov_gen.tolist(),
            cov_true=self.cov_true.tolist(),
            cov_detector=self.cov_detector.tolist(),
        )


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
        n_samples: How many nature events the run used.
        mc_ratio: MC events per nature event; `n_samples_mc` is the count.
        seed: The resolved weight-init seed, so a run drawn from entropy can
            still be repeated with `--seed`.
        mmd_test: The held-out MMD at `best_epoch`, or `None` if it is not a
            number.
        best_epoch: Zero-indexed, into the history arrays.
        gaussian_params: Present exactly when `dataset` is Gaussian.
        variables: The observables in column order. Present unless `dataset`
            is Gaussian.
        origins: Which config layer supplied each option. Metadata about the
            run rather than a parameter of it, hence the underscore on disk.
    """

    batch_size: _Positive
    n_samples: _Positive
    mc_ratio: Annotated[float, msgspec.Meta(gt=0)]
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
        is_gaussian: bool = self.dataset == DatasetName.gaussian
        if (self.variables is None) != is_gaussian:
            raise ValueError(
                "`variables` must be given for jets and for arrays, and only for them"
            )
        if (self.gaussian_params is not None) != is_gaussian:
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
    def n_samples_mc(self) -> int:
        """How many MC events the run used."""
        return mc_sample_count(self.n_samples, self.mc_ratio)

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
        return msgspec.json.decode(path.read_bytes(), type=RunConfig)
    except msgspec.DecodeError as error:
        raise ValueError(f"{path}: {error}") from error


def write_run_config(run_dir: Path, config: RunConfig, /) -> Path:
    """Write `config` as a run directory's `config.json`, for people to read."""
    path: Path = run_dir / RUN_CONFIG_FILE
    encoded: bytes = msgspec.json.format(msgspec.json.encode(config), indent=2)
    _ = path.write_text(_compact_variables(encoded.decode()), encoding="utf-8")
    return path
