# Project Structure

The package lives under `src/` and is importable as `deconvolve`.

```text
src/deconvolve/                      Python package
├── __init__.py               Pins KERAS_BACKEND=jax, x64 mode from STANDARD_PRECISION (see tech-stack.md)
├── __main__.py                Fallback entry point (python -m deconvolve)
├── cli.py                    Unified Typer command tree; `deconvolve` script targets cli:app
├── py.typed                  PEP 561 marker
├── api/                       What `import deconvolve` offers; everything else is internal
│   ├── unfolding.py            `unfold`, `load`, `Unfolding`, `Baseline`
│   ├── plots.py                `Plot`: figures a notebook can show
│   └── datasets.py             Built-in samples in the form `unfold` takes
├── config/                    Layered CLI configuration (see configuration.md)
│   ├── layers.py               Discovery and merge of TOML layers; stdlib-only leaf
│   ├── spec.py                 Command tree introspected from the live Typer app
│   └── show.py                 `deconvolve config show` rendering (Rich)
├── coretypes/
│   ├── events.py              Split, Events, ZXY, Populations, DatasetSplits
│   ├── configs.py             GaussianConfig, REQUIRED_KEYS, and RunConfig: config.json's only reader and writer
│   ├── results.py             UnfoldingPopulations, VariableOutcome, IBUResult
│   ├── observables.py         `Observable`: titles, symbols and axes; `latex_text`
│   ├── descriptions.py        `observables.json`, and which `Observable` a variable gets
│   ├── constants.py           Zenodo record, cache layout, JET_OBS
│   ├── enums.py                LogLevel, DatasetName (CLI choice enums)
│   ├── shapes.py               `static_jaxtyping`, or a no-op stand-in when it is not installed
│   └── types.py                TypedDicts and array aliases (annotation-space only)
├── data/
│   ├── arrays.py               `RawEvents`: any source in physical units; input checks, standardizing
│   ├── sample.py               `Sample`: one run's events; `load_sample` rebuilds them from a run
│   ├── config.py               YAML config parsing, sigma promotion, gaussian_config_from_params
│   ├── datasets.py             ArrayDataset (host container), DatasetSplits, DeconvolveDataset, caching
│   ├── jets.py                 Jet substructure loading, standardization (JET_OBS, load_jet_dataset)
│   ├── device.py                Device-resident training form (TrainSplit/EvalSplit, batch order)
│   └── download.py              One-time Zenodo download
├── baselines/
│   ├── _shared.py              The baselines' shared populations and skip-if-done check
│   ├── ibu.py                   IBU (Iterative Bayesian Unfolding) baseline
│   ├── omnifold_host.py         OmniFold baseline, host half (see omnifold.md)
│   └── _omnifold_worker.py     PEP 723 script; TensorFlow, never imported (own `.lock` beside it)
├── uncertainty/
│   ├── design.py                Bootstrap x seed grid: resampling, one cell, loading
│   ├── variance.py              Two-way ANOVA components, covariances, quantile binning
│   └── report.py                Decomposition table, variance.npz, correlation.pdf
├── training/
│   ├── models.py               Generator and discriminator architectures
│   ├── state.py                TrainState, RunCarry, EpochParams, TrainResult, params.npz
│   ├── objectives.py           Losses, penalties and weight normalization
│   ├── steps.py                Gradients and the disc/gen/eval steps
│   ├── selection.py            Checkpoint selection by detector-level MMD
│   ├── engine.py               Fused JAX training program: the epoch loop and `train()`
│   └── mmd.py                  Weighted MMD, the checkpoint-selection signal
├── evaluation/
│   ├── metrics.py              Distance metrics on device (Wasserstein, JS, triangular, sliced)
│   ├── runs.py                 Reading completed runs back: dataset, weights, `apply_to_runs`
│   ├── tables.py               Rich tables of a metrics file
│   ├── evaluate.py             Scores a run's test set and writes metrics.json
│   └── plotting.py             Detector-level, particle-level, and loss curve plots
├── workflows/
│   ├── fitting.py              `fit` in memory and `write_run`, shared by the CLI and the API
│   ├── train.py                Training and reload workflow behind `deconvolve train`
│   ├── plot.py                 Redraw behind `deconvolve plot`
│   ├── report.py               Redraw-if-stale, then compile, behind `deconvolve report`
│   └── leakage.py              Data-poisoning leakage check behind `deconvolve leakage-check`
├── reporting/
│   ├── report.py               Renders and compiles the PDF dossier (see reporting.md)
│   ├── inputs.py               Hash record of what each output was made from (see reporting.md)
│   └── templates/
│       └── report.tex          LaTeX skeleton `report.py` fills in; see reporting.md
└── instrumentation/
    ├── settings.py             `Config`, and `session`, which every API call runs inside
    ├── progress.py             Progress bar: Rich in a terminal, a display handle in Jupyter
    ├── timing.py               Optional per-phase wall clock (see timing.md)
    └── logging_config.py       Rich structured application logging

params/                        Gaussian config YAML files
├── 1d_default.yaml
├── 2d_correlated.yaml
├── 4d_correlated.yaml
└── 6d_correlated.yaml

scripts/
├── submit.zsh                  SLURM submission script
├── submit_omnifold.zsh          OmniFold against an existing run dir (see omnifold.md)
├── submit_hparam.zsh            Packed hyperparameter arm sweep (paired on seed)
├── submit_precision.zsh         float32 vs float64 paired ensemble
└── submit_uncertainty.zsh       Packed bootstrap x seed grid (see uncertainty.md)

tests/                         pytest tests (601 cases; `just test`, or `just test-fast`)
Justfile                       Dev recipes: just validate / lint-fix / test / type-check / ci
.github/workflows/ci.yml       Check, test matrix (3.12-3.14), and docs build
runs/<timestamp>Z/             One run. Two files at the top, the rest below:
├── config.json                Every knob that produced the run
├── report.pdf                  `deconvolve report` output; the thing a human reads
└── artifacts/                  Everything else, flat -- see reporting.md
    ├── generator.keras, discriminator.keras, params.npz, history.npz
    ├── metrics.json, metrics_ibu.json, ibu_outcomes.json, ibu_weights.npz, timings_ibu.json
    ├── metrics_omnifold.json, omnifold_weights.npz, timings_omnifold.json
    ├── timings.json            Merged across passes (see timing.md)
    ├── timings_shared.json     Figure drawing, which belongs to every method (see timing.md)
    ├── detector_level.pdf, particle_level.pdf, losses.pdf, selection.pdf
    ├── events.npz              Only for a user's own arrays, which nothing else can rebuild
    ├── observables.json        Only if observables were described
    ├── inputs.json             Hashes of what the figures and report were made from
    └── report.tex               The filled-in template, kept for debugging
.cache/                        Regenerable cache; relocatable via DECONVOLVE_CACHE_DIR (see caching.md)
├── gaussian_*.npz              Generated Gaussian datasets, keyed on the promoted covariances
├── mass.npz, mult.npz, ...      Per-variable jet caches from the Zenodo download
└── jax/                         XLA persistent compilation cache
```

Module-level detail lives in docstrings, rendered under `docs/api/` by
`scripts/gen_api_docs.py`.

The cubic-response sweep (`deconvolve sweep`, `src/deconvolve/experiments/`,
`scripts/submit_sweep.zsh`) has been retired and sits under `legacy/`, which is
a holding pen and not a supported path: it is not importable as `deconvolve`, not
covered by `just test`, and slated for deletion. Nothing in the package
references it.
