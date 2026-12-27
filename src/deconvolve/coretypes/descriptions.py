"""Which `Observable` describes each of a run's variables.

A run records the descriptions it was given beside its other artifacts, so the
figures and the report come out the same from Python and from the shell.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec

from .constants import ARTIFACTS_DIR, JET_OBS, artifacts_dir
from .enums import DatasetName
from .observables import Observable

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path
    from typing import Final

OBSERVABLES_FILE: Final = "observables.json"


def write_observables(run_dir: Path, observables: Mapping[str, Observable], /) -> Path:
    """Record how a run's observables are to be shown."""
    path: Path = artifacts_dir(run_dir) / OBSERVABLES_FILE
    encoded: bytes = msgspec.json.format(
        msgspec.json.encode(dict(observables)), indent=2
    )
    _ = path.write_bytes(encoded)
    return path


def read_observables(run_dir: Path, /) -> dict[str, Observable]:
    """The descriptions a run was given; empty if there were none."""
    path: Path = run_dir / ARTIFACTS_DIR / OBSERVABLES_FILE
    if not path.exists():
        return {}
    try:
        return msgspec.json.decode(path.read_bytes(), type=dict[str, Observable])
    except msgspec.DecodeError as error:
        raise ValueError(f"{path}: {error}") from error


def describe(
    dataset: DatasetName, variables: Sequence[str], given: Mapping[str, Observable], /
) -> dict[str, Observable]:
    """Each variable's description, with whatever is known about it filled in.

    Only a jet run starts from `JET_OBS`. A user's own column called `m` is not
    a jet mass.

    Raises:
        ValueError: `given` names something the run does not have.
    """
    unknown: list[str] = [name for name in given if name not in variables]
    if unknown:
        raise ValueError(
            f"observables describes {', '.join(map(repr, unknown))}, but this run's "
            f"variables are {', '.join(variables)}"
        )
    known: Mapping[str, Observable] = JET_OBS if dataset == DatasetName.jets else {}
    described: dict[str, Observable] = {}
    for name in variables:
        base: Observable = known.get(name, Observable())
        override: Observable = given.get(name, Observable())
        described[name] = msgspec.structs.replace(
            base,
            **{
                field: value
                for field, value in msgspec.structs.asdict(override).items()
                if value is not None
            },
        )
    return described
