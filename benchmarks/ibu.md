# NumPy IBU performance

The timed region fits each variable with ten iterations and computes event
weights. Data generation, loading, imports, scoring and file I/O are excluded.
The saved Gaussian run uses 399,964 fit events per variable and its held-out
test population. Synthetic cases use every fourth generated event for timing
weight application only. They are unsuitable for measuring generalization.

| Population | Bins | Baseline (51b33e8) | Optimized | Speedup |
| --- | --- | ---: | ---: | ---: |
| Gaussian run, two variables | 6 and 5 | 172.59 ms | 83.56 ms | 2.07× |
| Synthetic, 100k | 12 | 23.65 ms | 12.88 ms | 1.84× |
| Synthetic, 1M | 10 | 248.63 ms | 123.08 ms | 2.02× |

These are local medians on macOS arm64 with NumPy 2.5.5. The paired experiment
alternated implementation order over six repetitions after a warm-up. It checked
exact equality of edges, bin weights and event weights on each workload.
Set `RUN_DIR` to an equivalent Gaussian run in the schema supported by
each checkout. On the original baseline, omit the second argument to
`load_populations`. Run the following from each checkout’s root.

```sh
uv run --no-sync python - <<'PY'
import os
from pathlib import Path
from timeit import repeat

import numpy as np
from deconvolve.baselines import ibu
from deconvolve.coretypes import DEFAULT_PURITY_THRESHOLD

def measure(columns):
    def fit():
        results = []
        for gen, sim, data, target in columns:
            result = ibu.unfold_variable("x", 10, DEFAULT_PURITY_THRESHOLD, gen, sim, data)
            model = result.reweighting
            assert model is not None
            results.append((model.edges, model.bin_weights, result.weights_for(target)))
        return results

    bins = [edges.size - 1 for edges, _, _ in fit()]
    print(bins, np.median(repeat(fit, number=1, repeat=6)) * 1000, "ms")

run_dir = Path(os.environ["RUN_DIR"])
config = ibu.load_run_config(run_dir)
fit, test = ibu.load_populations(config, run_dir)
measure([(fit.mc.z[:, i], fit.mc.x[:, i], fit.data[:, i], test.mc.z[:, i])
         for i in range(config.dim)])

rng = np.random.default_rng(42)
for n in (100_000, 1_000_000):
    gen = rng.normal(size=n).astype(np.single)
    sim = gen + rng.normal(0, 0.3, n).astype(np.single)
    data = rng.normal(0.2, 1, n).astype(np.single)
    measure([(gen, sim, data, gen[::4])])
PY
```

The direct purity search scans the remaining population for each candidate.
Distributions requiring many candidate scans can favor the previous sorting
approach. The crossover for linear versus binary bin assignment also depends
on hardware and array layout. The 16-interior-edge cutoff keeps the linear
path within the range where it won locally.

Response counts now accumulate as integers before conversion to standard
precision. Above 2²⁴ events in a single cell this can correct saturation in
the old float32 increment loop, so equality at that scale is not guaranteed.
