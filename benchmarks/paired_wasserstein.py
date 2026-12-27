# Pyrefly checks the array shapes here; ty cannot parse them.
# ty: ignore[invalid-type-form]
"""Compare paired and separate scoring for sliced W1 or all per-axis metrics.

srun -N1 -n1 --gpus-per-task=1 uv run benchmarks/paired_wasserstein.py
uv run benchmarks/paired_wasserstein.py --allow-cpu --events 1024 --repeats 2
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from functools import partial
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
    STD_PREC,
    load_run_config,
)
from deconvolve.evaluation import metrics as m

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol

    from deconvolve.coretypes import JointMetricRecord
    from jax import Array
    from jax.stages import Wrapped
    from shape_extensions import IntVar

    type Samples = m.DeviceSamples[Any, Any, Any]

    class _Device(Protocol):
        @property
        def platform(self) -> str: ...

        @property
        def device_kind(self) -> str: ...


RTOL = 1e-5
ATOL = 1e-6


def _unpaired_entry(samples: Samples) -> JointMetricRecord:
    """The original two-pass implementation, retained as a control."""
    was = m._sliced_wasserstein(samples.unweighted())
    now = m._sliced_wasserstein(samples)
    return {
        "sliced_wasserstein_before": float(was),
        "sliced_wasserstein_after": float(now),
        "sliced_wasserstein_improvement_pct": float(
            m.improvement(before=was, after=now)
        ),
    }


def _inputs(args: argparse.Namespace) -> tuple[dict[str, Samples], Array | None]:
    if args.run_dir is None:
        rng = np.random.default_rng(42)
        shape = (args.events, args.dim)
        ref = rng.standard_normal(shape, dtype=STD_PREC)
        comp = rng.standard_normal(shape, dtype=STD_PREC)
        comp[:, 0] += 0.3
        weights = np.exp(-0.3 * comp[:, 0])
        return {"synthetic": m.DeviceSamples.from_host(ref, comp, weights)}, None

    config = load_run_config(args.run_dir)
    fit, test = ibu.load_populations(config, args.run_dir)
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
    }, jnp.asarray(weights) if args.per_dim else None


def _elapsed_ms(start: int) -> float:
    return (perf_counter_ns() - start) / 1_000_000


N_BINS = 100


def _existing_metrics[N: IntVar, M: IntVar, D: IntVar](
    samples: m.DeviceSamples[N, M, D], *, marginal_weights: Array[[D, M]] | None
) -> tuple[m.MetricSet[D], m.MetricSet[D]]:
    return m.metrics_per_dim(samples.unweighted(), N_BINS), m.metrics_per_dim(
        samples, N_BINS, marginal_weights=marginal_weights
    )


def _compile(
    samples: Samples, *, per_dim: bool, marginal_weights: Array | None
) -> dict[str, Any]:
    """One kernel per executable. Compilation can include persistent cache hits."""
    if per_dim:
        weights = samples.weights if marginal_weights is None else marginal_weights
        args = (
            samples.ref,
            samples.comp,
            weights,
            jnp.asarray(m._bin_edges(samples.ref, samples.comp, N_BINS)),
        )
        kernels = (m._metrics_kernel, m._paired_metrics_kernel)
    else:
        directions = jnp.asarray(
            m._sliced_directions(samples.ref.shape[1])[:, : m._SLICED_BLOCK]
        )
        args = (*m._standardize(samples), directions)
        kernels = (m._projected_w1, m._paired_projected_w1)
    for array in args:
        _ = array.block_until_ready()
    report = {}
    for name, kernel in zip(("existing", "paired"), kernels, strict=True):
        start = perf_counter_ns()
        # The typing-only jit signature exposes the call but hides lowering.
        lowered = cast("Wrapped", kernel).lower(*args)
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


def _check(samples: Samples) -> dict[str, Any]:
    """Check every projected distance before averaging can conceal differences."""
    scaled = m._standardize(samples)
    unit = scaled.unweighted()
    directions = m._sliced_directions(samples.ref.shape[1])
    block = m._SLICED_BLOCK
    mismatches = 0
    maximum = np.zeros(2, dtype=STD_PREC)
    for i in range(0, m.SLICED_PROJECTIONS, block):
        d = jnp.asarray(directions[:, i : i + block])
        expected = np.stack(
            [np.asarray(m._projected_w1(*s, d)) for s in (unit, scaled)]
        )
        actual = np.asarray(m._paired_projected_w1(*scaled, d))
        mismatches += np.count_nonzero(
            ~np.isclose(actual, expected, rtol=RTOL, atol=ATOL)
        )
        maximum = np.maximum(maximum, np.max(np.abs(actual - expected), axis=1))
    return {
        "projection_mismatches": int(mismatches),
        "max_abs_before": float(maximum[0]),
        "max_abs_after": float(maximum[1]),
    }


def _time_call[T](method: Callable[[Samples], T], samples: Samples) -> tuple[float, T]:
    """Time through the host read that synchronizes device work."""
    start = perf_counter_ns()
    result = method(samples)
    return _elapsed_ms(start), result


def _measure[T](
    samples: Samples,
    repeats: int,
    warmups: int,
    existing: Callable[[Samples], T],
    paired: Callable[[Samples], T],
) -> tuple[dict[str, Any], list[tuple[T, T]]]:
    """Time host-returning methods, alternating order and excluding warmups."""
    for array in samples:
        _ = array.block_until_ready()
    pairs: list[tuple[T, T]] = []
    times = np.empty((repeats, 2), dtype=np.double)
    for i in range(-warmups, repeats):
        if i % 2 == 0:
            existing_ms, baseline = _time_call(existing, samples)
            paired_ms, candidate = _time_call(paired, samples)
        else:
            paired_ms, candidate = _time_call(paired, samples)
            existing_ms, baseline = _time_call(existing, samples)
        pairs.append((baseline, candidate))
        if i >= 0:
            times[i] = existing_ms, paired_ms
    medians = np.median(times, axis=0)
    return {
        "ref_shape": samples.ref.shape,
        "comp_shape": samples.comp.shape,
        "existing_ms": times[:, 0].tolist(),
        "paired_ms": times[:, 1].tolist(),
        "existing_median_ms": float(medians[0]),
        "paired_median_ms": float(medians[1]),
        "speedup": float(medians[0] / medians[1]),
    }, pairs


def benchmark(samples: Samples, repeats: int, warmups: int) -> dict[str, Any]:
    timing, pairs = _measure(samples, repeats, warmups, _unpaired_entry, m.joint_entry)
    score_mismatches = 0
    for expected, actual in pairs:
        for key in ("sliced_wasserstein_before", "sliced_wasserstein_after"):
            if not np.isclose(actual[key], expected[key], rtol=RTOL, atol=ATOL):
                score_mismatches += 1
    agreement = _check(samples)
    return {
        **timing,
        "existing": pairs[-1][0],
        "paired": pairs[-1][1],
        "agreement": {**agreement, "score_mismatches": score_mismatches},
        "passed": score_mismatches == 0 and agreement["projection_mismatches"] == 0,
    }


def benchmark_per_dim(
    samples: Samples,
    repeats: int,
    warmups: int,
    *,
    marginal_weights: Array | None = None,
) -> dict[str, Any]:
    """Compare each metric on every axis, before and after weighting."""
    timing, pairs = _measure(
        samples,
        repeats,
        warmups,
        partial(_existing_metrics, marginal_weights=marginal_weights),
        partial(
            m.paired_metrics_per_dim, n_bins=N_BINS, marginal_weights=marginal_weights
        ),
    )
    agreement = {}
    passed = True
    for i, stage in enumerate(("before", "after")):
        for j, metric in enumerate(m.MetricSet._fields):
            expected = np.stack([base[i][j] for base, _ in pairs])
            actual = np.stack([candidate[i][j] for _, candidate in pairs])
            close = np.isclose(actual, expected, rtol=RTOL, atol=ATOL)
            passed = passed and bool(close.all())
            agreement[f"{metric}_{stage}"] = {
                "existing": expected[-1].tolist(),
                "paired": actual[-1].tolist(),
                "max_abs_by_axis": np.max(np.abs(actual - expected), axis=0).tolist(),
                "mismatches": int(np.count_nonzero(~close)),
            }
    return {**timing, "agreement": agreement, "passed": passed}


def _parse_args() -> tuple[argparse.Namespace, _Device]:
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
        "--per-dim",
        action="store_true",
        help="Compare W1, JS and triangular discrimination per axis",
    )
    _ = parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(
            "paired-metrics.json" if args.per_dim else "paired_wasserstein.json"
        )
    if min(args.events, args.dim, args.warmups, args.repeats) < 1:
        parser.error("sizes, warmups and repeats must be positive")
    device = cast("_Device", jax.devices()[0])
    if device.platform != "gpu" and not args.allow_cpu:
        parser.error(f"Expected a GPU, got {device}. Use --allow-cpu for local checks.")
    return args, device


def main() -> None:
    args, device = _parse_args()
    print(f"JAX {jax.__version__} on {device.device_kind}", flush=True)
    inputs, marginal_weights = _inputs(args)
    report = {
        "device": device.device_kind,
        "backend": device.platform,
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "numpy": np.__version__,
        "dtype": np.dtype(STD_PREC).name,
        "jax_enable_x64": jax.config.jax_enable_x64,
        "cache_dir": jax.config.jax_compilation_cache_dir,
        "xla_flags": os.environ.get("XLA_FLAGS"),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "run_dir": str(args.run_dir) if args.run_dir else None,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "rtol": RTOL,
        "atol": ATOL,
        "kernels": _compile(
            next(iter(inputs.values())),
            per_dim=args.per_dim,
            marginal_weights=marginal_weights,
        ),
    }
    if args.per_dim:
        report.update(mode="per_dim", n_bins=N_BINS)
        run = partial(benchmark_per_dim, marginal_weights=marginal_weights)
    else:
        report.update(
            mode="joint",
            projections=m.SLICED_PROJECTIONS,
            seed=m.SLICED_SEED,
            block=m._SLICED_BLOCK,
        )
        run = benchmark
    levels = {}
    for name, samples in inputs.items():
        row = run(samples, args.repeats, args.warmups)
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
