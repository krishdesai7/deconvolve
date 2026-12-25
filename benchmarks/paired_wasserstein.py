"""Compare production and paired sliced W1 on one JAX device.

srun -N1 -n1 --gpus-per-task=1 uv run benchmarks/paired_wasserstein.py
uv run benchmarks/paired_wasserstein.py --allow-cpu --events 1024 --repeats 2
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, cast

import deconvolve  # ruff: ignore[unused-import] -- set precision before tracing
import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
from deconvolve.baselines import ibu
from deconvolve.coretypes import (
    DEFAULT_PURITY_THRESHOLD,
    STANDARD_PRECISION,
    load_run_config,
)
from deconvolve.evaluation import metrics as m

if TYPE_CHECKING:
    from deconvolve.coretypes import JointMetricRecord


RTOL = 1e-5
ATOL = 1e-6


@jax.jit
def _paired(
    ref: jax.Array, comp: jax.Array, weights: jax.Array, directions: jax.Array
) -> jax.Array:
    """Only the signed masses vary. Both rows share coordinates and sort order."""
    a = jnp.matmul(ref, directions, precision=jax.lax.Precision.HIGHEST)
    b = jnp.matmul(comp, directions, precision=jax.lax.Precision.HIGHEST)
    both = jnp.stack((jnp.ones_like(weights), weights))
    result: jax.Array = jax.vmap(m._cdf_gap_integral, in_axes=(None, None, 0))(
        a, b, both
    )
    return result


def _standardize(samples: m.DeviceSamples) -> m.DeviceSamples:
    ref, comp, weights = samples
    centre = jnp.mean(ref, axis=0)
    spread = jnp.std(ref, axis=0)
    scale = jnp.where(spread > 0, spread, 1.0)
    return m.DeviceSamples((ref - centre) / scale, (comp - centre) / scale, weights)


def paired_entry(samples: m.DeviceSamples) -> JointMetricRecord:
    """Mirror joint_entry, including the host reduction and transfer per block."""
    scaled = _standardize(samples)
    directions = m._sliced_directions(samples.ref.shape[1])
    block = m._SLICED_BLOCK
    parts = [
        np.asarray(_paired(*scaled, jnp.asarray(directions[:, i : i + block])))
        for i in range(0, m.SLICED_PROJECTIONS, block)
    ]
    before, after = map(float, np.mean(np.concatenate(parts, axis=1), axis=1))
    return {
        "sliced_wasserstein_before": before,
        "sliced_wasserstein_after": after,
        "sliced_wasserstein_improvement_pct": m.improvement(before, after),
    }


def _inputs(args: argparse.Namespace) -> dict[str, m.DeviceSamples]:
    if args.run_dir is None:
        rng = np.random.default_rng(42)
        shape = (args.events, args.dim)
        ref = rng.standard_normal(shape, dtype=STANDARD_PRECISION)
        comp = rng.standard_normal(shape, dtype=STANDARD_PRECISION)
        comp[:, 0] += 0.3
        weights = np.exp(-0.3 * comp[:, 0])
        return {"synthetic": m.DeviceSamples.from_host(ref, comp, weights)}

    config = load_run_config(args.run_dir)
    fit, test = ibu.load_populations(config)
    weights = np.stack(
        [
            ibu.unfold_variable(
                name,
                10,
                DEFAULT_PURITY_THRESHOLD,
                fit.mc.z[:, i],
                fit.mc.x[:, i],
                fit.data[:, i],
            ).weights_for(test.mc.z[:, i])
            for i, name in enumerate(config.variable_names)
        ]
    )
    joint = ibu.joint_weights(weights)
    return {
        "detector": m.DeviceSamples.from_host(test.data, test.mc.x, joint),
        "particle": m.DeviceSamples.from_host(test.require_truth(), test.mc.z, joint),
    }


def _elapsed_ms(start: int) -> float:
    return (perf_counter_ns() - start) / 1_000_000


def _compile(samples: m.DeviceSamples) -> dict[str, Any]:
    """One block per executable. Compilation can include persistent cache hits."""
    directions = jnp.asarray(
        m._sliced_directions(samples.ref.shape[1])[:, : m._SLICED_BLOCK]
    )
    args = (*_standardize(samples), directions)
    for array in args:
        _ = array.block_until_ready()
    report = {}
    for name, kernel in (("existing", m._projected_w1), ("paired", _paired)):
        start = perf_counter_ns()
        lowered = kernel.lower(*args)
        lower_ms = _elapsed_ms(start)
        start = perf_counter_ns()
        executable = lowered.compile()
        compile_ms = _elapsed_ms(start)
        memory = executable.memory_analysis()
        report[name] = {
            "lower_ms": lower_ms,
            "compile_or_load_ms": compile_ms,
            "temporary_bytes": getattr(memory, "temp_size_in_bytes", None),
        }
    return report


def _check(samples: m.DeviceSamples) -> dict[str, Any]:
    """Check every projected distance before averaging can conceal differences."""
    scaled = _standardize(samples)
    unit = scaled.unweighted()
    directions = m._sliced_directions(samples.ref.shape[1])
    block = m._SLICED_BLOCK
    mismatches = 0
    maximum = np.zeros(2, dtype=STANDARD_PRECISION)
    for i in range(0, m.SLICED_PROJECTIONS, block):
        d = jnp.asarray(directions[:, i : i + block])
        expected = np.stack(
            [np.asarray(m._projected_w1(*s, d)) for s in (unit, scaled)]
        )
        actual = np.asarray(_paired(*scaled, d))
        mismatches += np.count_nonzero(
            ~np.isclose(actual, expected, rtol=RTOL, atol=ATOL)
        )
        maximum = np.maximum(maximum, np.max(np.abs(actual - expected), axis=1))
    return {
        "projection_mismatches": int(mismatches),
        "max_abs_before": float(maximum[0]),
        "max_abs_after": float(maximum[1]),
    }


def benchmark(samples: m.DeviceSamples, repeats: int, warmups: int) -> dict[str, Any]:
    """One measurement includes all directions, both weights and host reductions."""
    methods = (m.joint_entry, paired_entry)
    for array in samples:
        _ = array.block_until_ready()
    score_mismatches = 0
    results: dict[int, JointMetricRecord] = {}
    times = np.empty((repeats, 2), dtype=np.double)
    for i in range(-warmups, repeats):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            start = perf_counter_ns()
            result = methods[j](samples)
            # Both paths synchronize every block via np.asarray before returning.
            elapsed = _elapsed_ms(start)
            if i >= 0:
                times[i, j] = elapsed
            results[j] = result
        for key in ("sliced_wasserstein_before", "sliced_wasserstein_after"):
            if not np.isclose(results[1][key], results[0][key], rtol=RTOL, atol=ATOL):
                score_mismatches += 1
    agreement = _check(samples)
    medians = np.median(times, axis=0)
    return {
        "ref_shape": samples.ref.shape,
        "comp_shape": samples.comp.shape,
        "existing_ms": times[:, 0].tolist(),
        "paired_ms": times[:, 1].tolist(),
        "existing_median_ms": float(medians[0]),
        "paired_median_ms": float(medians[1]),
        "speedup": float(medians[0] / medians[1]),
        "existing": results[0],
        "paired": results[1],
        "agreement": {**agreement, "score_mismatches": score_mismatches},
        "passed": score_mismatches == 0 and agreement["projection_mismatches"] == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument(
        "--run-dir", type=Path, help="Regenerate IBU weights and score both levels"
    )
    _ = parser.add_argument(
        "--events", type=int, default=100_000, help="Synthetic events per sample"
    )
    _ = parser.add_argument("--dim", type=int, default=6, help="Synthetic dimensions")
    _ = parser.add_argument("--warmups", type=int, default=2)
    _ = parser.add_argument("--repeats", type=int, default=10)
    _ = parser.add_argument(
        "--allow-cpu", action="store_true", help="Allow local correctness checks"
    )
    _ = parser.add_argument(
        "--output", type=Path, default=Path("paired_wasserstein.json")
    )
    args = parser.parse_args()
    if min(args.events, args.dim, args.warmups, args.repeats) < 1:
        parser.error("sizes, warmups and repeats must be positive")
    device = cast("Any", jax.devices()[0])
    if device.platform != "gpu" and not args.allow_cpu:
        parser.error(f"Expected a GPU, got {device}. Use --allow-cpu for local checks.")
    print(f"JAX {jax.__version__} on {device.device_kind}", flush=True)
    inputs = _inputs(args)
    report = {
        "device": device.device_kind,
        "backend": device.platform,
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "numpy": np.__version__,
        "dtype": np.dtype(STANDARD_PRECISION).name,
        "jax_enable_x64": jax.config.jax_enable_x64,
        "cache_dir": jax.config.jax_compilation_cache_dir,
        "xla_flags": os.environ.get("XLA_FLAGS"),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "run_dir": str(args.run_dir) if args.run_dir else None,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "rtol": RTOL,
        "atol": ATOL,
        "projections": m.SLICED_PROJECTIONS,
        "seed": m.SLICED_SEED,
        "block": m._SLICED_BLOCK,
        "kernels": _compile(next(iter(inputs.values()))),
    }
    levels = {}
    for name, samples in inputs.items():
        row = benchmark(samples, args.repeats, args.warmups)
        levels[name] = row
        print(
            f"{name}  existing {row['existing_median_ms']:.3f} ms  "
            f"paired {row['paired_median_ms']:.3f} ms  {row['speedup']:.3f}x",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _ = args.output.write_text(
        json.dumps({**report, "levels": levels}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(args.output)
    if not all(row["passed"] for row in levels.values()):
        raise SystemExit("Numerical agreement failed. See the JSON for differences.")


if __name__ == "__main__":
    main()
