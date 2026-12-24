"""What each output in a run directory was made from, by content hash.

`artifacts/inputs.json` maps an output (`"figures"`, `"report.pdf"`) to the
SHA-256 of every input it was built from. An output is stale when those hashes
no longer match the ones on disk. Hashes rather than modification times,
because copying a run between machines resets the times.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from typing import TYPE_CHECKING, cast

from ..coretypes import ARTIFACTS_DIR, artifacts_dir

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Mapping
    from pathlib import Path
    from typing import Final

INPUTS_FILE: Final = "inputs.json"


def hash_text(text: str, /) -> str:
    """SHA-256 of `text`."""
    return hashlib.sha256(text.encode()).hexdigest()


def hash_files(paths: Iterable[Path], /) -> dict[str, str]:
    """SHA-256 of each file by name, leaving out any that do not exist."""
    hashes: dict[str, str] = {}
    for path in paths:
        if path.exists():
            with path.open(mode="rb") as file:
                hashes[path.name] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


def _read(run_dir: Path, /) -> dict[str, dict[str, str]]:
    path: Path = run_dir / ARTIFACTS_DIR / INPUTS_FILE
    if not path.exists():
        return {}
    return cast(
        typ="dict[str, dict[str, str]]",
        val=json.loads(s=path.read_text(encoding="utf-8")),
    )


def _write(run_dir: Path, records: Mapping[str, Mapping[str, str]], /) -> None:
    path: Path = artifacts_dir(run_dir) / INPUTS_FILE
    partial: Path = path.with_suffix(".json.partial")
    _ = partial.write_text(
        encoding="utf-8", data=json.dumps(obj=records, indent=2) + "\n"
    )
    _ = partial.replace(target=path)


def changes(run_dir: Path, output: str, current: Mapping[str, str], /) -> list[str]:
    """Why `output` is stale given its `current` input hashes; empty if it is not."""
    recorded: dict[str, str] | None = _read(run_dir).get(output)
    if recorded is None:
        return ["no record of what it was made from"]
    return [
        *(f"{name} is new" for name in current if name not in recorded),
        *(f"{name} is gone" for name in recorded if name not in current),
        *(
            f"{name} changed"
            for name, digest in current.items()
            if name in recorded and recorded[name] != digest
        ),
    ]


@contextmanager
def recording(
    run_dir: Path, output: str, current: Mapping[str, str], /
) -> Generator[None]:
    """Record `current` as the inputs of `output` once the block has made it.

    The old record goes first, so a block that fails part way leaves `output`
    stale rather than vouched for by the record of its last good version.
    """
    records: dict[str, dict[str, str]] = _read(run_dir)
    if records.pop(output, None) is not None:
        _write(run_dir, records)
    # No `finally`: a failure must skip the write below.
    yield  # ruff: ignore[fallible-context-manager]
    _write(run_dir, {**_read(run_dir), output: dict(current)})
