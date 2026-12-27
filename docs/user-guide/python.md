<!-- markdownlint-disable no-inline-html -->
# Python and Notebooks

Everything `deconvolve` does from the shell it also does from Python, on your own arrays. Nothing is written to disk until you ask.

```python
import deconvolve as dcv

result = dcv.unfold(z_gen, x_sim, x_data, z_truth=z_truth, variables=["m", "w"])

result.weights             # one weight per row of z_gen, with mean 1
result.plot()              # detector and particle level; a notebook shows it
```

---

## The events

Every array has one row per event and one column per observable, and the same observables in the same order.

| Argument  | What it holds                                                            |
| --------- | ------------------------------------------------------------------------ |
| `z_gen`   | Simulated events at particle level                                       |
| `x_sim`   | The same events at detector level, row for row                           |
| `x_data`  | The measured events, at detector level                                   |
| `z_truth` | The particle level of `x_data`, where it is known. Optional: [see below](#data-without-truth) |

- Lists, NumPy arrays and DataFrames all work. One-dimensional input is one observable.
- There can be any number of MC events for each data event.
- Use whatever units you like. Each observable is standardized for you, by the mean and width of `z_gen`, and the figures are in your units. The one exception is a large offset with a small spread, such as a Unix time: single precision cannot hold the detail, so you are asked to subtract the offset first.
- `variables` names the observables. By default they are the columns' names if `z_gen` is a DataFrame, and `dim_0`, `dim_1` and so on if not.

Arrays that do not fit together, or that contain NaN, are refused before anything trains, and the message names the one at fault.

!!! note
    `z_truth` is only ever used to score the result. The networks never see it.

---

## The settings

The settings are keywords of `unfold`, with the names and defaults of [`deconvolve train`](cli.md). Keep them in a dictionary to use them again:

```python
settings = dict(n_layers=3, hidden_units=128, n_epochs=200, lr_g=1e-4)

result = dcv.unfold(z_gen, x_sim, x_data, z_truth=z_truth, seed=0, **settings)
again = dcv.unfold(z_gen, x_sim, x_data, z_truth=z_truth, seed=1, **settings)
```

`seed` is drawn at random if you do not give one, and `result.seed` says what it was.

!!! note
    Python does not read `deconvolve.toml` or the `DECONVOLVE_TRAIN_*` variables, so a notebook gives the same answer wherever it runs. Variables that say where things live, such as `DECONVOLVE_CACHE_DIR`, still apply.

---

## The result

```python
print(result)                       # a summary
result.weights_for(z_gen[:10])      # weigh other events, in your units
result.metrics["particle_dim_0"]    # scores for one observable
result.history["val_d"]             # one value per epoch
result.config                       # every setting of the run
result.generator                    # the Keras model
```

`weights` covers all of the MC, including the events the networks were trained on. `metrics`, the figures and the baselines use only the held-out test split, a fifth of the events, exactly as the command line does. The [metrics](evaluation.md) are in standardized units, so they can be compared between observables.

---

## Figures

```python
result.plot()                       # both levels
result.plot("detector")
result.plot("particle")
result.plot("losses").save("losses.pdf")
result.plot("selection")            # how the epoch was chosen
```

`plot` returns an object that a notebook shows as an image. Its `save` takes any format Matplotlib knows, and its `figures` are the Matplotlib figures themselves, one per page.

The figures use LaTeX if it is installed, and Matplotlib's own STIX fonts if not.

### Describing the observables

By default a panel is labelled with the variable's name and covers the full range of both samples. Give an `Observable` for anything better. Any part of it may be left out, and so may any variable:

```python
observables = {
    "dim_0": dcv.Observable(
        title="Jet Mass", symbol=r"$m$ [GeV]", xlim=(45, 55), bins=20
    ),
}
result.plot("detector", observables=observables)
```

`title` and `symbol` may contain LaTeX math. `symbol` also labels the variable in the report. None of this can change a weight or a score.

---

## Baselines

```python
ibu = result.ibu()
ibu.weights                         # one row per observable
ibu.metrics                         # laid out as result.metrics is
result.plot("particle")             # now with IBU
```

<!-- no-run -->
```python
omnifold = result.omnifold(n_iterations=5)
```

A baseline that has run is included in every later figure, and in what you save. Its weights are for the MC events of the test split. The options are those of [`deconvolve baseline`](baselines.md).

<span style="font-variant: small-caps;">OmniFold</span> runs in a process of its own, and needs `uv` on `PATH` to install TensorFlow for it the first time.

---

## Saving, loading and the shell

```python
run_dir = result.save()             # runs/<timestamp>, or a path you give
result.save("runs/mass-and-width", observables=observables)

again = dcv.load("runs/mass-and-width")
again.weights
```

This is the [run directory](reporting.md#run-directory-layout) that `deconvolve train` writes, with your events added as `artifacts/events.npz`. Every command works on it, as long as it has [truth](#data-without-truth):

```shell
deconvolve baseline omnifold runs/mass-and-width
deconvolve report runs/mass-and-width
```

`load` opens any run, including one trained from the shell. `save(plots=False)` skips the figures, which `deconvolve plot` can draw later. An existing run is never overwritten.

<!-- no-run -->
```python
result.report()                     # returns the path of report.pdf
```

The report needs LaTeX. It is part of a run directory, so a result that has not been saved is saved first.

---

## Data without truth

A real measurement has no `z_truth`. Leave it out:

```python
measured = dcv.unfold(z_gen, x_sim, x_data)
measured.weights
measured.plot("losses")
measured.plot("selection")
measured.save()
```

There is then nothing to compare with, so `metrics`, the level figures, the baselines and the report raise an error that says so. The shell commands refuse such a run too, including `deconvolve plot`. Draw its other two figures from Python, with `dcv.load(run_dir).plot("losses")` and `.plot("selection")`.

---

## Progress, messages and other behaviour

```python
dcv.Config.set(progress=False)      # from here on

with dcv.Config(latex=False):       # inside the block
    result.plot("losses").save("draft.pdf")


@dcv.Config(log_level="info")       # inside the function
def scan(widths):
    return [
        dcv.unfold(z_gen, x_sim, x_data, hidden_units=width) for width in widths
    ]
```

| Option      | Default     | What it does                                                               |
| ----------- | ----------- | -------------------------------------------------------------------------- |
| `progress`  | `True`      | Show a progress bar in a terminal or notebook. A batch log never gets one  |
| `log_level` | `"warning"` | The level of the `deconvolve` logger, and no other                         |
| `latex`     | `"auto"`    | Whether figures use LaTeX. `"auto"` uses it if it is installed             |
| `timing`    | `True`      | Record how long each phase takes, for `save` to write                      |

---

## Samples to try it on

```python
toy = dcv.datasets.gaussian(n_samples=20_000)
result = dcv.unfold(**toy, n_epochs=20)
```

<!-- no-run -->
```python
jets = dcv.datasets.jets(["m", "w"], n_samples=100_000)     # downloaded once
result = dcv.unfold(**jets)
result.plot(observables={v: dcv.datasets.JET_OBSERVABLES[v] for v in ["m", "w"]})
```

Both return the arguments of `unfold` as a dictionary, in physical units. [Datasets](datasets.md) describes them. On the jets, `unfold` gives the weights `deconvolve train` would with the same settings. On a Gaussian the two differ a little, because the command line does not standardize it.

---

## Good to know

- Import `deconvolve` before `keras`. It chooses Keras's backend, which cannot be changed afterwards.
- A fit is one compiled program, so interrupting the kernel takes effect only when it finishes.
