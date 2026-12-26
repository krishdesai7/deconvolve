# A Python API for Deconvolve

**Date:** 2026-12-26
**Branch:** `feat/api`, forked from `feat/n-samples` at 401a99d
**Status:** revised after Krish's first review; awaiting approval

"Decided" marks what Krish chose. Everything else is a proposal.

## Why

Deconvolve is pleasant from the shell and awkward from Python, and most of its
users work in notebooks. Today `import deconvolve` exposes only CLI commands,
`workflows.run` returns nothing, figures are only ever written to PDF, and
fitting your own arrays means chaining internals from five modules. Nothing,
the CLI included, offers a supported way to unfold data that is not a Gaussian
toy or the Zenodo jets.

**Who it is for (decided).** Someone who arrives with `z_gen`, `x_sim`,
`x_data`, perhaps `z_truth`, and any number of settings. They leave with
whatever they want: a weight array, one figure, or the full
`runs/<timestamp>` directory the CLI writes.

**Success** is that person going from arrays to weights and a figure in one
cell, without reading about our internals.

## Goals

- One call from arrays to a result. Truth is optional for training only.
- Everything a run directory holds is reachable from the result, in memory.
- `save()` writes the directory the CLI writes, and `deconvolve evaluate`,
  `plot`, `report` and `baseline` all work on it.
- Nothing is written to the working directory unless asked.

## Non-goals

- Any change to the method: networks, loss, selection and defaults stay as they
  are. This is plumbing.
- Different feature counts for `z` and `x`. Both networks take one `dim`, and
  the figures and IBU pair the columns. The API says so in its error.
- Training on your own arrays from the shell. The saved format makes it easy to
  add later.
- A Python route to the `uncertainty` design, which is a cluster workflow.

**Anti-goal:** a second training path. If the API and the CLI can drift apart,
this has failed.

## Approaches

For passing configuration:

| | Trade-off |
| --- | --- |
| A. Keywords on the call | Every choice is visible where the result is made; long signature |
| B. Global and scoped, like `pl.Config` | Short calls; a cell run earlier can silently change a physics result |
| **C. Split by what the setting does (decided)** | What changes the answer is a keyword; what changes only the experience is in `Config` |

For the shape of the call, a function returning a result beats an
estimator with `fit`: there is no useful state between constructing and
fitting, and a fitted object that can be refitted invites stale results.

## The API

```python
import deconvolve as dcv

result = dcv.unfold(
    z_gen, x_sim, x_data, z_truth=z_truth,
    variables=["m", "w"], n_layers=3, hidden_units=128, n_epochs=200,
)
result.weights                    # one per MC event, in the order given, mean 1
result.metrics                    # the metrics.json mapping
result.plot()                     # shows in the notebook
result.plot("losses").save("losses.pdf")
result.ibu(); result.omnifold()   # run a baseline; later figures include it
result.save()                     # runs/<timestamp>, or a path you give
result.report()                   # the PDF report

again = dcv.load("runs/2026-12-26T101500Z")   # any run, the CLI's too
```

### `unfold(z_gen, x_sim, x_data, *, z_truth=None, variables=None, **settings)`

The settings are real, typed, documented keywords, not a `**kwargs`: `n_layers`,
`hidden_units`, `n_epochs`, `batch_size`, `n_disc_steps`, `lr_g`, `lr_d`,
`lambda_dispersion`, `objective`, `seed`, `data_seed`. Names and defaults match
`deconvolve train`, and a test compares the two. `objective` also accepts its
string. There is no `n_samples` or `mc_ratio`: the arrays decide both.

**Settings files are ignored.** Python reads neither `deconvolve.toml` nor
`DECONVOLVE_TRAIN_*`, for the reason B was rejected. The variables that say where
things live, such as `DECONVOLVE_CACHE_DIR`, still apply.

**Arrays.** Anything `np.asarray` accepts, of any real dtype. One-dimensional
input is one feature. Values are narrowed to the package's precision first and
standardized after, so a reload repeats the same arithmetic. If `variables` is
not given and `z_gen` is a DataFrame, its column names are used; otherwise
`dim_0`, `dim_1`, and so on. If two DataFrames hold the same names in different
orders, that is an error rather than a silent mismatch.

**Standardization.** Every column, at both levels, is shifted and scaled by
`z_gen`'s mean and standard deviation, as the jet loader does today. Figures are
in the user's units. Metrics are in standardized units, as for jets.

**Errors** name the argument and the fix, before anything trains:

- a different number of rows in `z_gen` and `x_sim`, or `x_data` and `z_truth`
- a different number of features between any two arrays
- NaN or infinity, with how many rows are affected
- a constant column in `z_gen`, which cannot be standardized
- `variables` of the wrong length, or with duplicates
- too few events (the existing check)

### The result

An `Unfolding`, returned by both `unfold` and `load`. Apart from gaining
baselines and remembering where it was saved, it does not change.

| Member | What it is |
| --- | --- |
| `weights` | One per row of `z_gen`, in input order, mean 1 |
| `weights_for(z)` | The same weight function on other events, in the user's units and on the same scale as `weights` |
| `metrics` | Test-split scores in `metrics.json`'s layout; computed on first use |
| `history`, `best_epoch`, `seed`, `config` | As a run directory records them |
| `generator` | The Keras model, for those who want it |
| `plot(kind=None, *, observables=None)` | `"detector"`, `"particle"`, `"losses"` or `"selection"`; by default both levels |
| `ibu(...)`, `omnifold(...)` | Runs the baseline with the CLI's options and defaults, keeps it on the result, and returns its weights and metrics |
| `save(path=None, *, plots=True, observables=None)` | Writes the run directory and returns its path |
| `report(*, observables=None)` | Builds the report and returns the PDF's path; saves the run first if it has not been saved |

`weights` covers all MC, including events the generator trained on. `metrics`
and the figures use only the held-out test split, exactly as the CLI does, and
the docstrings say so. Baseline weights are per test event for the same reason.

Printing a result gives a few lines: event counts, observables, selected epoch,
effective sample size, and which baselines have run. It never triggers a
computation.

### Figures

`plot` returns a small object that a notebook displays as PNG, with `.figures`
(Matplotlib figures, one per page) and `.save(path)`. A bare Matplotlib `Figure`
from this package does not display in IPython (checked), and rendering has to
happen inside the package's style, so both are the wrapper's job.

### Describing the observables (requested)

The jets carry titles, symbols and axis ranges (`JET_OBS`). Users can supply the
same for their own, wherever something is drawn:

```python
obs = {"m": dcv.Observable(title="Jet Mass", symbol=r"$m$ [GeV]", xlim=(0, 75))}
result.plot(observables=obs)
result.report(observables=obs)
```

- `Observable(title=None, symbol=None, xlim=None, bins=None)`. Any field, or any
  observable, may be left out. The defaults are the variable's name for both
  texts, the full range of the two samples, and the current number of bins.
- A key that is not one of the run's variables is an error.
- `title` and `symbol` may contain LaTeX math. Variable names are escaped, since
  an ordinary name like `jet_mass` is a LaTeX error.
- `symbol` also labels the observable in the report's tables.
- `save` and `report` record them in `artifacts/observables.json`, so
  `deconvolve plot` and `deconvolve report` draw the same thing from the shell,
  and `load` brings them back. The file is an input to the figures, so editing
  it makes `report` redraw them. `plot` alone writes nothing.
- They are presentation only: nothing here can change a weight or a score.
- The jets' own descriptions are available as `dcv.datasets.JET_OBSERVABLES`.
  `JET_OBS` and this share one type, so there is one way to describe an
  observable.

### `Config`

```python
dcv.Config.set(progress=False)        # from here on
with dcv.Config(latex=False): ...     # inside the block
@dcv.Config(progress=False)           # inside the function
def scan(): ...
```

`set` is global; `Config(...)` takes effect only on entering the block or the
function, so decorating a function never changes the session. Unknown options
are errors. Nested scopes restore what they found, also after an exception.

| Option | Default | Effect |
| --- | --- | --- |
| `progress` | `True` | A progress bar per fit, where there is somewhere to draw one |
| `log_level` | `"warning"` | The `deconvolve` logger, and only that one |
| `latex` | `"auto"` | LaTeX in figures; auto uses it if it is installed |
| `timing` | `True` | Record phase timings for `save()` |

**Progress.** In a terminal, `rich.progress`. In Jupyter, a small HTML bar updated
through `IPython.display`. Anywhere else, such as a batch log, nothing. Rich
alone will not do: in Jupyter its live display imports `ipywidgets`, and without
it shows a warning and no bar (checked in a real kernel, rich 15.0.0). The
IPython route was checked in the same kernel, updating from a callback inside a
compiled `lax.scan`, as training would. The CLI keeps its log lines.

**LaTeX.** It stays the default wherever it is installed, and the figures are
unchanged there. Today a machine without it gets an error (checked). Simply
turning it off does look bad (rendered and compared): the default wide font
crowds the panels, the legend moves onto the histogram, and it reads
`\textsc{Deconvolve}` literally. With Matplotlib's bundled STIX fonts and plain
method names the layout matches the LaTeX version closely, without small caps,
so that is the fallback. It applies to the CLI as well. The report still needs
LaTeX. `latex=True` on a machine without it is an error.

The API never calls `configure_logging`, which replaces the root handlers and
belongs to the CLI. It prints no timing table.

### Built-in samples

`dcv.datasets.gaussian(...)` and `dcv.datasets.jets(...)` return the four arrays
in physical units, under the same names, so `dcv.unfold(**dcv.datasets.jets())`
works. Jets then match a CLI run with the same settings. Gaussians will not
quite, because the CLI does not standardize them.

## The run directory

A run records settings, not events: every later command rebuilds the sample.
That cannot work for a user's arrays, so:

- `config.json` gets a third dataset kind, `arrays`. `n_samples` and `mc_ratio`
  come from the array lengths, and `variables` is required.
- `artifacts/events.npz` holds the arrays as given, narrowed, before
  standardization, with truth only if there was some. About 50 MB for 500k
  nature and 500k MC events with six features.
- One function rebuilds the sample from a config and its run directory. The
  baselines, `evaluate`, `plot` and `load` all use it. `load_splits` takes only
  the config today, so its signature changes.

`arrays` is not a source `train` or `uncertainty` can generate, so both refuse
`--dataset arrays` with a message pointing at `dcv.unfold`.

`save` refuses a directory that already holds a run, as `--run-dir` does. With
`plots=True` it writes the same files as `deconvolve train`: models, parameters,
history, metrics, timings and figures, plus those of any baseline that has run.
Loading a run and saving it elsewhere works too.

## Data without truth (decided)

Without `z_truth` you can train, and that is all. `weights`, `weights_for`,
`history` and `save` work. Scoring, the detector- and particle-level figures,
the baselines and the report raise one error saying that they need `z_truth`.
The shell commands do the same on a saved run.

- The check comes first, before a baseline fits anything. OmniFold would
  otherwise train for many minutes and then fail at scoring.
- `plot("losses")` and `plot("selection")` still work. They describe the
  training, compare nothing with truth, and are how someone with real data
  judges whether the fit converged. This is my reading of "you can only train".
- `save()` leaves out the metrics and the two level figures, and says so in the
  log.

`z_truth` reaches only `Populations.truth`, so no network sees it: the critical
constraint is untouched.

## Structure

- A new subpackage, `deconvolve/api/`, holds `unfold`, `Unfolding` and `Config`.
  It depends on `workflows`, and nothing depends on it except the package root.
- `workflows/train.py` separates into building a sample, fitting, and writing a
  run. `deconvolve train` and `unfold` both call the last two.
- The baselines separate the same way, into fitting on populations and handling
  a run directory. OmniFold's worker gets a temporary directory when there is
  no run.
- `deconvolve.__all__` becomes `unfold`, `load`, `Unfolding`, `Observable`,
  `Config` and `datasets`. The CLI command functions leave the package root; the console
  script imports from `deconvolve.cli`. Nothing in the repository imports them
  from the root.

## Limits to document

- `import deconvolve` must come before `import keras`; the existing error says so.
- A fit is one compiled program, so interrupting the kernel takes effect only
  when it finishes.
- OmniFold still needs `uv` on `PATH`.

## Testing

- **Same path:** the jets loader and `unfold` on the same events and seeds give
  identical weights (small synthetic cache; no download).
- **Round trip:** `unfold`, `save`, `load` returns identical weights and
  metrics, and `deconvolve evaluate --force` rewrites the same `metrics.json`.
- **Same files:** `save()` and `deconvolve train` produce the same file list,
  apart from `events.npz`.
- **No truth:** fit, weights, save, load, losses and selection work; everything
  else raises the one error, from the API and from the shell, and OmniFold does
  so before its worker starts.
- **Observables:** partial descriptions, an unknown key, a name with an
  underscore, and a recorded description reaching the shell's `plot` and
  `report`.
- **Input:** each error above; float64, integers, 1-D, DataFrame columns
  (through a stand-in, so pandas is not a dependency); row order of `weights`.
- **Config:** each form, nesting, restoring after an exception, and decorating
  without changing the session.
- **Figures:** a PNG representation exists, and drawing works without LaTeX.
- **Progress:** each of the three cases, with the Jupyter one stubbed.
- **Quiet:** `unfold` writes nothing to the working directory and leaves the root
  logger alone.

## Documentation

A "Python and notebooks" page in the user guide, a Python tab beside the shell
steps in the quickstart, a short README example, and `notes/agent/` updates for
the structure, data model and run directory. The page's code is run by a test.

## Left to the builder

- Names and layout inside `deconvolve/api/`.
- The look of the HTML progress bar.
