r"""One-time download of jet substructure data from Zenodo (record 3548091).

Downloads Pythia26 and Herwig Z+jets Delphes datasets (17 `.npz` files each),
extracts the substructure variables, saves per-variable `.npz` files to
`CACHE_DIR` (`.cache/`, or wherever `DECONVOLVE_CACHE_DIR` points), and deletes
the raw downloads.

## Degenerate jets

Two of the observables are undefined for a small number of jets. For
$\beta = 1$ the jet width is $\tau_1$, so $\tau_{21} = \frac{\tau_2}{\tau_1}$;
a jet of one constituent has neither, both vanish and the ratio is
$\frac00$. This is the case for around 100-300 jets per array. A jet that soft
drop grooms down to a single prong has $m_{\text{sd}} = 0$, so
$\ln \rho = \ln \left( \frac{m_{\text{sd}}^2}{p_T^2} \right) = -\infty$. This is
the case for a few hundred more jets per array.

`_get_var` computes each observable only where it is defined and fills the
rest with a stated value: `_ONE_PRONG_TAU21` and `LOG_RHO_FLOOR`.

The usual alternative is to nudge the denominator or the log argument by an
epsilon, and it is worse in three ways.

1. It hides the convention inside a number that reads like a rounding
   allowance.
2. It depends on the dtype the raw arrays happen to arrive in. For example
   $10^{-50}$ (used in OmniFold) is below the smallest `float32` denormal, so
   if arrays were stored as `float32`, it would round away and hand back `NaN`
   for exactly the jets it was meant to protect.
3. An epsilon scaled to the data, such as $10^{-12} \times \text{mean}(p_T^2)$
   (used in OmniFold), is a *different* epsilon for each of the four arrays,
   which puts the floor of $\ln\rho$ in a different place for nature than for
   MC. Several hundred jets per array sit on that floor and thousands more are
   compressed against it, so the discriminator gets handed a spike whose
   position differs between the classes for reasons that have nothing to do
   with physics. The four arrays are two samples that get compared to each
   other; an observable that means something slightly different in each is
   not a comparison.

The one-prong $\tau_{21}$ is assigned zero, matching OmniFold's published
convention, though it is a convention rather than a measurement -- and not
obviously the right limit, since zero is what a cleanly two-pronged jet
approaches, which a one-constituent jet is not.
"""

from __future__ import annotations

import logging
import urllib.request
from typing import TYPE_CHECKING, cast

import numpy as np
from rich.progress import Progress, TaskID

from ..coretypes import (
    CACHE_DIR,
    CACHE_FILENAMES,
    GENERATORS,
    LOG_RHO_FLOOR,
    N_FILES,
    STANDARD_PRECISION,
    SUBSTRUCTURE_VARIABLES,
    ZENODO_RECORD,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from logging import Logger
    from pathlib import Path
    from typing import Final

    from numpy.typing import NDArray

logger: Logger = logging.getLogger(name=__name__)

PID_CHARGE: Final[np.uintc] = np.uintc(0x5228849)


def _download_url(generator: str, file_idx: int) -> str:
    return (
        f"https://zenodo.org/record/{ZENODO_RECORD}/files/"
        f"{generator}_Zjet_pTZ-200GeV_{file_idx}.npz?download=1"
    )


def _download_file(url: str, dest: Path, progress: Progress, task_id: TaskID) -> None:
    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            progress.update(
                task_id,
                total=total_size,
                completed=min(block_num * block_size, total_size),
            )

    # urlretrieve honours file:// and any other scheme urllib knows, so pin it to
    # https before opening. Callers only ever pass _download_url output, which is
    # built from a hardcoded https://zenodo.org prefix; this keeps that true if
    # the helper ever grows another caller.
    if not url.startswith("https://"):
        raise ValueError(f"refusing to fetch non-https URL: {url!r}")
    # ruff: ignore[suspicious-url-open-usage]
    _ = urllib.request.urlretrieve(url, filename=dest, reporthook=_progress)
    logger.info("Downloaded %s", dest)


_ONE_PRONG_TAU21: Final[float] = 0.0


# Only the low 28 bits encode particle types, with two bits per charge + 1.
_MAX_PID_INDEX: Final[int] = 13
_CHARGE_BY_PID: Final[NDArray[np.int8]] = (
    (PID_CHARGE >> (2 * np.arange(_MAX_PID_INDEX + 1, dtype=np.uintc))) & 3
).astype(np.int8) - 1


def _constituents(
    data: Mapping[str, NDArray[np.floating]], ptype: str, /
) -> tuple[NDArray[STANDARD_PRECISION], NDArray[np.int8]]:
    """Read pt and signed charge from zero-padded (pt, y, phi, pid/10) rows."""
    particles: NDArray[np.floating] = data[f"{ptype}_particles"]
    if particles.ndim != 3 or particles.shape[2] < 4:
        raise ValueError(
            f"{ptype}_particles has shape {particles.shape}; "
            "expected (jets, constituents, >=4)"
        )
    # Validate before narrowing so negative or oversized IDs cannot wrap.
    ids = particles[..., 3] * 10
    _ = np.rint(ids, out=ids)
    low, high = ids.min(), ids.max()
    if not (low >= 0 and high <= _MAX_PID_INDEX):
        raise ValueError(
            f"{ptype}_particles carries pid indices in "
            f"[{low}, {high}]; PID_CHARGE only encodes "
            f"[0, {_MAX_PID_INDEX}]"
        )
    pt = particles[..., 0].astype(STANDARD_PRECISION)
    return pt, _CHARGE_BY_PID[ids.astype(np.uint8)]


def _safe_ratio(
    numerator: NDArray[STANDARD_PRECISION], denominator: NDArray[STANDARD_PRECISION], /
) -> NDArray[STANDARD_PRECISION]:
    """`numerator / denominator`, zero where the jet carries no pt at all.

    Same `where=` discipline as the tau21 and sdm branches: an empty jet is a
    degenerate input to guard explicitly, not a nan to propagate into the
    standardization statistics of every other event.
    """
    return np.divide(
        numerator,
        denominator,
        out=np.zeros(shape=denominator.shape, dtype=STANDARD_PRECISION),
        where=denominator > 0.0,
    )


def _get_var(
    data: Mapping[str, NDArray[np.floating]], var: str, ptype: str, /
) -> NDArray[STANDARD_PRECISION]:
    """Per-jet observables from the stored arrays, including tau21 and log rho."""
    match var:
        case "m":
            return data[f"{ptype}_jets"][:, 3].astype(dtype=STANDARD_PRECISION)
        case "M":
            return data[f"{ptype}_mults"].astype(dtype=STANDARD_PRECISION)
        case "w":
            return data[f"{ptype}_widths"].astype(dtype=STANDARD_PRECISION)
        case "tau21":
            tau2: NDArray[STANDARD_PRECISION] = data[f"{ptype}_tau2s"].astype(
                dtype=STANDARD_PRECISION
            )
            width: NDArray[STANDARD_PRECISION] = data[f"{ptype}_widths"].astype(
                dtype=STANDARD_PRECISION
            )
            return np.divide(
                tau2,
                width,
                out=np.full(
                    shape=width.shape,
                    fill_value=_ONE_PRONG_TAU21,
                    dtype=STANDARD_PRECISION,
                ),
                where=width > 0,
            )
        case "zg":
            return data[f"{ptype}_zgs"].astype(dtype=STANDARD_PRECISION)
        case "sdm":
            sdm: NDArray[STANDARD_PRECISION] = data[f"{ptype}_sdms"].astype(
                dtype=STANDARD_PRECISION
            )
            jet_pt: NDArray[STANDARD_PRECISION] = data[f"{ptype}_jets"][:, 0].astype(
                dtype=STANDARD_PRECISION
            )
            rho_sq: NDArray[STANDARD_PRECISION] = (sdm / jet_pt) ** 2
            return np.log(
                rho_sq,
                out=np.full(
                    shape=rho_sq.shape,
                    fill_value=LOG_RHO_FLOOR,
                    dtype=STANDARD_PRECISION,
                ),
                where=rho_sq > 0,
            )
        case "lha":
            return data[f"{ptype}_lhas"].astype(dtype=STANDARD_PRECISION)
        case "ang2":
            return data[f"{ptype}_ang2s"].astype(dtype=STANDARD_PRECISION)
        case _:
            raise ValueError(f"Unknown variable '{var}'")


def _constituent_vars(
    data: Mapping[str, NDArray[np.floating]], ptype: str, /
) -> dict[str, NDArray[STANDARD_PRECISION]]:
    """Compute all four observables from a single decode of the particles."""
    pt, charge = _constituents(data, ptype)
    total_pt = pt.sum(axis=1)
    root_pt: NDArray[STANDARD_PRECISION] = np.sqrt(pt)  # Jet charge uses kappa = 1/2.
    # Only the count needs an explicit mask for zero-pt padding.
    populated = cast("NDArray[np.bool]", (charge != 0) & (pt > 0))
    return {
        "q": _safe_ratio((charge * root_pt).sum(axis=1), root_pt.sum(axis=1)),
        "f_ch": _safe_ratio((np.abs(charge) * pt).sum(axis=1), total_pt),
        "n_ch": np.asarray(
            np.count_nonzero(populated, axis=1), dtype=STANDARD_PRECISION
        ),
        "ptd": _safe_ratio(np.sqrt(np.square(pt).sum(axis=1)), total_pt),
    }


def _ensure_shard(dest: Path, gen: str, idx: int, progress: Progress, /) -> None:
    """Download one shard unless it is already cached."""
    if dest.exists():
        logger.info("%s: already downloaded", dest.name)
        return
    task_id: TaskID = progress.add_task(description=dest.name, total=None)
    _download_file(_download_url(generator=gen, file_idx=idx), dest, progress, task_id)
    progress.remove_task(task_id)


_COLUMN_KEYS: Final[tuple[str, ...]] = tuple(
    f"{ptype}_{var}" for var in SUBSTRUCTURE_VARIABLES for ptype in ("gen", "sim")
)


def _level_observables(
    data: Mapping[str, NDArray[np.floating]], ptype: str, /
) -> dict[str, NDArray[STANDARD_PRECISION]]:
    """Combine constituent and stored observables for one level."""
    derived = _constituent_vars(data, ptype)
    return {
        var: derived[var] if var in derived else _get_var(data, var, ptype)
        for var in SUBSTRUCTURE_VARIABLES
    }


def _shard_observables(path: Path, /) -> dict[str, NDArray[STANDARD_PRECISION]]:
    """Every observable, both levels, for one downloaded shard."""
    # An NpzFile decompresses on every access. Load each member once.
    with np.load(file=path) as handle:
        shard: dict[str, NDArray[np.floating]] = {
            key: handle[key] for key in handle.files
        }
    return {
        f"{ptype}_{var}": values
        for ptype in ("gen", "sim")
        for var, values in _level_observables(shard, ptype).items()
    }


def _fetch_generator(
    gen: str,
    cache_dir: Path,
    progress: Progress,
    all_raw_paths: list[Path],
) -> dict[str, NDArray[STANDARD_PRECISION]]:
    """One generator's observables, reduced shard by shard.

    Returns `{"<ptype>_<var>": values}` over every event, never the raw arrays.
    Appends each shard path to `all_raw_paths` so the caller can delete the raw
    downloads once the per-variable caches have been written.

    Reducing inside the loop rather than concatenating first makes `particles`
    affordable and correct. Affordable: the constituent arrays are the bulk of the
    release, and holding both generators' at `STANDARD_PRECISION` would be ~6 GB against
    ~50 MB of derived observables. Correct: the constituent axis is padded to the
    longest jet *in that array*, which differs between shards and even between `gen` and
    `sim` in one shard (116 against 94 in file 0), so a buffer preallocated from the
    first shard cannot hold the rest -- it raises on the first wider one.

    Concatenating the reductions also drops the assumption that every shard
    carries the same number of events.
    """
    logger.info("Downloading %s (%d files)", gen, N_FILES)

    files: list[Path] = [
        cache_dir / f"{gen}_Zjet_pTZ-200GeV_{i}.npz" for i in range(N_FILES)
    ]
    for i, path in enumerate(iterable=files):
        all_raw_paths.append(path)
        _ensure_shard(path, gen, i, progress)

    columns: dict[str, list[NDArray[STANDARD_PRECISION]]] = {
        key: [] for key in _COLUMN_KEYS
    }
    for path in files:
        for key, values in _shard_observables(path).items():
            columns[key].append(values)

    return {key: np.concatenate(parts) for key, parts in columns.items()}


def download_jet_data(cache_dir: Path = CACHE_DIR) -> None:
    """Download Pythia26/Herwig data from Zenodo, extract variables, save to cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    raw_data: dict[str, dict[str, NDArray[STANDARD_PRECISION]]] = {}
    all_raw_paths: list[Path] = []

    with Progress() as progress:
        for gen in GENERATORS:
            raw_data[gen] = _fetch_generator(gen, cache_dir, progress, all_raw_paths)
            n_events: int = len(next(iter(raw_data[gen].values())))
            logger.info("%s: %d events loaded", gen, n_events)

    # Herwig = data (nature), Pythia26 = MC (synthetic)
    nature: dict[str, NDArray[STANDARD_PRECISION]] = raw_data["Herwig"]
    synthetic: dict[str, NDArray[STANDARD_PRECISION]] = raw_data["Pythia26"]

    logger.info(msg="Extracting substructure variables...")
    for var in SUBSTRUCTURE_VARIABLES:
        out_path: Path = cache_dir / f"{CACHE_FILENAMES[var]}.npz"
        # `savez`, not `savez_compressed`. These observables are very nearly
        # incompressible: measured on representative data, DEFLATE lands at ~0.94
        # of raw for a continuous variable while costing ~20x on read.
        # Integer-valued variables (e.g. `mult`) compress to ~0.18, but the read
        # cost is paid on every run while the write happens once, so uncompressed
        # wins on balance. `np.load` reads either format identically, so this is
        # a write-side choice only.
        np.savez(
            file=out_path,
            z_true=nature[f"gen_{var}"],
            x_data=nature[f"sim_{var}"],
            z_gen=synthetic[f"gen_{var}"],
            x_sim=synthetic[f"sim_{var}"],
        )
        logger.info("Saved %s", out_path)

    # Clean up raw files
    for path in all_raw_paths:
        if path.exists():
            path.unlink()
    logger.info("Cleaned up %d raw files.", len(all_raw_paths))
    logger.info(msg="Jet data cached.")


if __name__ == "__main__":
    download_jet_data()
