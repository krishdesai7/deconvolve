# OmniFold

`deconvolve baseline omnifold` is the second comparison baseline, and the only part of
this repository that does not run in this repository's environment. Three facts
make that necessary: OmniFold needs TensorFlow, the project environment must
never hold TensorFlow, and Keras binds its backend once per interpreter. All
three are **intra-interpreter** constraints, so all three dissolve at a process
boundary. The Python version is not among them: the worker declares the project's
own range, `>=3.12,<3.15`.

`src/deconvolve/baselines/_omnifold_worker.py` carries a PEP 723 header with that
range plus `omnifold` and `tensorflow`, and `uv run --no-project` provisions
exactly that, in an interpreter that cannot import `deconvolve`. The two halves
exchange one `.npz` file. The header is what isolates the script: uv gives a
script with inline metadata its own environment whether or not `--no-project` is
passed (checked on uv 0.14.0). The flag states the intent, and matters only for
a script without a header, such as the tests' stubs.

**The `<3.15` bound is required.** TensorFlow publishes no 3.15 wheels, so without
it uv can pick an installed 3.15 and fail to resolve. The worker was pinned to
`==3.13.*` until TensorFlow 2.22.0 (2026-11-30) added 3.14 wheels. TensorFlow's
`h5py` requirement differs by wheel (`~=3.15.1` on 3.14, `<3.15` below), and PyPI's
JSON API shows only the latter, which makes 3.14 look unsatisfiable when it is not.

The worker is inside the package but is not part of it. Nothing imports it and
nothing may: its module-level `KERAS_BACKEND=tensorflow` would race the
package's `jax` pin. Two mechanisms keep it that way, both enforced rather than
documented — pyrefly and ty excuse only `**/*_worker.py`'s missing imports, and
`tests/test_omnifold.py::TestQuarantine` asserts the module is absent from
`sys.modules` and that TensorFlow is not importable at all.

**`uv` must be on `PATH` at runtime**, since it is what provisions the worker.
Its absence is translated into a readable message rather than a
`FileNotFoundError` from inside `subprocess`, because the fix is an install.

**No file beside the worker may share a name with one of its imports.** A script's
own directory goes on `sys.path[0]`. The host half used to be called `omnifold.py`,
so the worker's `from omnifold import MLP, DataLoader, MultiFold` found it instead
of the installed package, and died with "attempted relative import with no known
parent package". That is why it is `omnifold_host.py`;
`TestNothingShadowsTheWorkersImports` stops the collision coming back.

**The worker has its own lockfile**, `_omnifold_worker.py.lock`, beside it and
shipped in the wheel. It is not in `uv.lock`: that would put CUDA 12 and CUDA 13
wheels in one environment, where cuDNN, NCCL and NVSHMEM overwrite each other's
files. The lock freezes `omnifold` so that a baseline can be reproduced and an
upgrade is a visible commit. The host passes `--locked`, so a header edited
without relocking is an error; CI and `just validate` check the same thing.
To upgrade on purpose:

```shell
uv lock --script src/deconvolve/baselines/_omnifold_worker.py --upgrade-package omnifold
```

**Keep the header's `h5py` overrides in step with TensorFlow.** A lock assumes
every wheel of a release has the same requirements, and TensorFlow's do not (see
above), so a plain lock picks an `h5py` with no 3.14 wheel. Recheck them whenever
TensorFlow is upgraded.

uv still downloads the environment on first use, which needs outbound network, and compute nodes generally have
none. Warm it on a login node, the way the jet cache is warmed:

```shell
uv run --no-project --locked src/deconvolve/baselines/_omnifold_worker.py
```

## It runs on the CPU, silently, if TensorFlow cannot load CUDA

One unreachable CUDA library is enough for TensorFlow to skip registering every
GPU. It then runs on the CPU and **raises nothing** — the weights come back
correct, tens of times slower, and the baseline looks like it worked.

**No CUDA module is needed.** `tensorflow[and-cuda]` installs its own CUDA 12
libraries. Until December 2026 the scripts loaded `cudatoolkit/12.9`, because an
older TensorFlow (2.19) could not open `libcusolver.so.11` in Perlmutter's default
environment, which leads `LD_LIBRARY_PATH` with CUDA **13.2** trees. TensorFlow
2.22.0 gets the GPU there without the module, both with that path and with it
unset (checked 2026-12-24 with `benchmarks/_tf_probe_worker.py`). The worker
requires `tensorflow>=2.22` for that reason.

The likely cause of the old failure, never confirmed, is a soname collision.
`libcusparse.so.12` and `libcurand.so.10` have the same name in CUDA 12 and 13, so
the 13.2 path supplies them to a CUDA 12 build, and cuSOLVER depends on cuSPARSE.
2.22 tolerates this, but `_worker_env` in `omnifold_host.py` removes
`LD_LIBRARY_PATH` from the worker's environment anyway, so the result does not
depend on the site's defaults.

The worker therefore reports the device it used, and `_warn_if_on_cpu` warns when it was
not a GPU. That warning is the only signal this failure produces; do not silence
it. `benchmarks/gpu_coexistence.py` measures the whole thing and its README
section records the numbers.

What that benchmark also settled: a TensorFlow subprocess gets the GPU **even
with JAX's default 75% preallocation held by the parent**. The worker peaks at
1.07GB against the 9.4GB that survives, so no `XLA_PYTHON_CLIENT_*` tuning is
needed. That was the risk worth checking before any of this was written, and it
did not bind.

## A step in `submit.zsh`, and its own job for an existing run

`scripts/submit.zsh` runs OmniFold between IBU and the redraw. OmniFold alone
measured **~41 minutes** on the shipped configuration — 1.6M samples, twelve
observables, `niter=3`, 50 epochs — against ~4 for Deconvolve, so that job asks
for 75 minutes. It runs the baseline with its defaults, because the script's extra
flags go to `deconvolve train`.

`scripts/submit_omnifold.zsh` stays for a run made without OmniFold, or to rerun
it with different flags. It takes an existing run directory and asks for 75
minutes:

```zsh
sbatch scripts/submit_omnifold.zsh runs/<timestamp>Z
```

Both scripts then run `deconvolve report`, which redraws the figures and rebuilds
the PDF.

**`module` is not available in a batch script until it is initialised**, which
is what `scripts/_lmod.zsh` does and every script calling `module` sources
first. It is a shell function Lmod defines in a startup file that only an
interactive or login shell reads; a batch script is neither, so it reads
`/etc/zshenv` and `~/.zshenv` and nothing else, and the first `module load`
dies with `command not found: module` — under `set -e`, taking the job with
it. The asymmetry is confusing precisely because `whence module` at a login
prompt finds it; `zsh -c 'whence module'` is what the job actually sees.
The scripts now need it only for `texlive`. `tests/test_scripts.py` asserts the ordering,
and `zsh -n` parses every script — a shell script is otherwise covered by
nothing here.

## Getting OmniFold onto the figures

Presence is the mechanism, and it is the same one IBU has always used.
`_load_baseline_weights` returns one `BaselineOverlay` per `*_weights.npz` that
exists in `artifacts/` when the figures are drawn, so:

```zsh
deconvolve baseline omnifold runs/<timestamp>Z   # writes omnifold_weights.npz
deconvolve report runs/<timestamp>Z               # redraws with it, rebuilds the PDF
```

`report` sees that the weights are new and redraws first (see
[reporting.md](reporting.md)), reloading the saved generator rather than
training, so the redraw is cheap and the run is untouched. `deconvolve plot` and
`train --load-run` draw the same figures. The baseline commands log a pointer to
`deconvolve report` when they finish.

`evaluation.plotting.BaselineOverlay` is what made a second baseline cheap. The overlay
used to be a bare `ibu_weights: list[EventArray] | None` threaded through six
functions; with two baselines that would have become two parameters in six
signatures. It carries one weight vector **per dimension**, because IBU unfolds
each observable separately and its weights genuinely differ between them;
`omnifold_overlay` repeats a single vector across the dimensions, which is what
OmniFold needs — it reweights events, not observables. OmniFold draws crimson
dash-dot with triangles against IBU's cyan dotted squares, distinguished by
linestyle as well as colour so the panels survive greyscale printing.

The report's tables carry the third arm too: `render` reads
`metrics_omnifold.json` when it exists, and fills the two OmniFold columns with
dashes when it does not, because the template fixes the column count. Columns
run Sim, IBU, OmniFold, Deconvolve — the method under test last, where the eye lands,
behind what it is being compared against.

Eight columns do not fit at the default column padding. The six tables overran
the text block by ~24pt, which `pdflatex` reports as an overfull hbox and
_still compiles_ — so nothing failed and the numbers simply deconvolve off the page.
They now set `\tabcolsep` to 4pt and drop the method name from each improvement
heading (`impr. (\%)`, unambiguous because it sits beside its method's column).
`_TABLE_COLUMNS` is the one place the count lives, and a test asserts it against
the template's own `tabular` specification — the two have no other connection,
and had already drifted once.
