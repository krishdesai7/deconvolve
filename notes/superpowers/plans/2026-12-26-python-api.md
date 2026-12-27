# Python API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `import deconvolve as dcv; result = dcv.unfold(z_gen, x_sim, x_data)`, with weights, figures, baselines and a CLI-compatible run directory all reachable from `result`.

**Architecture:** Tasks 1 to 4 reshape existing code so that every dataset is the same thing (physical arrays plus a scale), and so that fitting and baselines work on data in memory, with directory handling around them. Tasks 5 to 7 give the figures, their descriptions and the settings a form Python can use. Tasks 8 to 10 add `deconvolve/api/`, a thin layer over that. The CLI's behaviour stays as it is, except where the spec says otherwise.

**Tech Stack:** Python, NumPy, JAX, Keras 3, msgspec, Matplotlib, Rich, Typer, pytest.

**Spec:** `notes/superpowers/specs/2026-12-26-python-api-design.md`

## Global Constraints

- All Python runs through `uv run --locked`. Export `DECONVOLVE_CACHE_DIR` to a writable scratch directory, or tests marked `writes_default_cache` are skipped.
- No network sees `z_truth`. It may reach only `Populations.truth`.
- No change to networks, loss, selection or defaults. A `deconvolve train` run gives the same weights before and after this branch.
- No lazy imports in new code. No new runtime dependency except `rich`, already installed through Typer, which becomes explicit. IPython stays optional: a module-level `try`/`except ImportError`.
- Python reads neither `deconvolve.toml` nor `DECONVOLVE_TRAIN_*`.
- The API never calls `configure_logging`, never touches the root logger, and writes nothing to the working directory unless asked.
- Tests: no float `==` (use `pytest.approx` or `np.testing`), raw strings for `match=`, 88 columns, small fits only (at most 2,000 events and 3 epochs).
- Every commit passes the hook (Ruff, Pyrefly, ty, complexipy). A task is done when `just validate` passes.

## Review Focus

- A user's column that shares a jet's name, such as `m`: keeps the user's order and label, and is never shown as jet mass (Task 5).
- A second fit before the first is saved: each `save` writes its own timings, history and weights (Task 9).
- Editing an input array in a later cell: the result does not change (Task 1).
- A column that only becomes constant in float32, such as `1e9` plus small noise: the constant-column error, not NaN weights (Task 1).
- A masked array: refused, since NumPy would silently drop the mask (Task 1).

## Files

| File | Responsibility |
| --- | --- |
| `data/arrays.py` (new) | `RawEvents`; coercion, standardization, `events.npz` |
| `data/sample.py` (new) | `Sample`, and rebuilding one from a `RunConfig` |
| `workflows/fitting.py` (new) | `TrainSettings`, `fit`, `write_run` |
| `coretypes/observables.py` (new) | `Observable` and `observables.json` |
| `instrumentation/settings.py` (new) | `Settings` and `Config` |
| `instrumentation/progress.py` (new) | The three progress cases |
| `api/unfolding.py`, `api/plots.py`, `api/datasets.py`, `api/__init__.py` (new) | `unfold`, `load`, `Unfolding`; `Plot`; built-in samples |
| `workflows/train.py`, `plot.py`, `report.py`; `evaluation/runs.py`, `evaluate.py`, `plotting.py`; `baselines/*`; `reporting/report.py`; `cli.py` | Reshaped as each task says |

Paths are under `src/deconvolve/`.

---

### Task 1: One path from arrays to splits

**Files:** Create `data/arrays.py`, `tests/_api.py`, `tests/test_arrays.py`. Modify `data/jets.py`, `data/datasets.py`, `data/__init__.py`.

**Interfaces — produces:**

```python
class RawEvents(NamedTuple):            # float32, physical units, 2-D
    z_gen: EventArray; x_sim: EventArray; x_data: EventArray
    z_truth: EventArray | None

type Scale = tuple[tuple[float, float], ...]   # (mu, sigma) per column

def coerce_events(z_gen: object, x_sim: object, x_data: object,
    z_truth: object | None = None, variables: Sequence[str] | None = None,
) -> tuple[RawEvents, tuple[str, ...]]: ...
def standardize(raw: RawEvents) -> tuple[RawEvents, Scale]: ...
def split_events(raw: RawEvents, batch_size: int, seed: int) -> DatasetSplits: ...
# data/jets.py
def load_jet_events(n_samples, cache_dir, variables, *, mc_ratio) -> RawEvents: ...
# data/datasets.py, on DeconvolveDataset
def gaussian_events(self, params: GaussianConfig, n_samples: int, mc_ratio: float) -> RawEvents: ...
# tests/_api.py
def toy_arrays(n_nature=600, n_mc=900, dim=2, seed=0) -> dict[str, NDArray[np.double]]
#   keys z_gen, x_sim, x_data, z_truth; unit-width Gaussians around 50, smeared by 0.5
```

- [ ] **Step 1: Write the failing tests** in `tests/test_arrays.py`

```python
@pytest.mark.parametrize("convert", [
    lambda a: a.astype(np.half), lambda a: a.astype(np.intc), np.ndarray.tolist])
def test_any_real_input_becomes_float32(convert):
    raw, _ = coerce_events(**{k: convert(v) for k, v in toy_arrays().items()})
    assert {a.dtype for a in raw} == {np.dtype(np.float32)}

def test_one_dimensional_input_is_one_feature():
    raw, names = coerce_events(np.arange(9.0), np.arange(9.0), np.arange(5.0))
    assert raw.z_gen.shape == (9, 1) and names == ("dim_0",)
    assert raw.z_truth is None

def test_later_edits_do_not_reach_the_events():
    arrays = {k: v.astype(np.float32) for k, v in toy_arrays().items()}
    raw, _ = coerce_events(**arrays)
    before = raw.z_gen.copy()
    arrays["z_gen"][:] = 0
    np.testing.assert_array_equal(raw.z_gen, before)
```

  `Frame` is a small stand-in with `columns` and `__array__`. Test that its names are used, that explicit `variables` win, and that the same names in a different order in `x_sim` raise `r"x_sim.*order"`.

  One parametrized test covers the errors. Each is a `ValueError` whose message matches:

  | Input | `match` |
  | --- | --- |
  | `x_sim` one row short | `r"z_gen has 900 rows.*x_sim has 899"` |
  | `z_truth` one row short | `r"x_data has 600 rows.*z_truth has 599"` |
  | `x_data` with 3 features | `r"x_data has 3 features.*z_gen has 2"` |
  | NaN in 4 rows of `x_data`, infinity in 1 | `r"x_data.*5 rows"` |
  | `1e300` in `z_gen` (infinite in float32) | `r"z_gen.*1 row"` |
  | constant second column of `z_gen` | `r"dim_1.*constant"` |
  | second column `1e9` + noise of width 1 | `r"dim_1.*constant"` |
  | `variables=["a"]` | `r"1 name.*2 features"` |
  | `variables=["a", "a"]` | `r"duplicate"` |
  | a `np.ma.MaskedArray` | `r"masked"` |
  | complex, string or object dtype | `r"real numbers"` |
  | 3-D array | `r"z_gen.*3 dimensions"` |

- [ ] **Step 2: Pin today's splits.** On the current code, add `test_jet_splits_are_unchanged` to `tests/test_jets.py` (using its `cache` fixture with noise added so columns differ) and `test_gaussian_splits_are_unchanged` to `tests/test_datasets.py`. Each compares a SHA-256 of the train, val and test arrays with a literal recorded now.
- [ ] **Step 3: Run.** `uv run --locked pytest tests/test_arrays.py tests/test_jets.py tests/test_datasets.py`. Expected: `test_arrays.py` fails on import; both pins pass.
- [ ] **Step 4: Implement `data/arrays.py`.** Always copy. Check finiteness and constancy (`min == max`) after narrowing. Keep the jet loader's per-column `mean()` and `std()`: `mean(axis=0)` sums in a different order and would change results.
- [ ] **Step 5: Rebuild the loaders on it.** `load_jet_dataset` becomes `load_jet_events`, `standardize`, `split_events`, with its signature and return value unchanged. `generate_gaussian_dataset` becomes `gaussian_events` then `split_events`; the cache file's format and key do not change.
- [ ] **Step 6: Run the same command.** Expected: PASS, both pins included.
- [ ] **Step 7: Commit** `refactor(data): build every dataset from the same raw events`

### Task 2: The `arrays` dataset kind

**Files:** Create `data/sample.py`, `tests/test_sample.py`. Modify `coretypes/enums.py`, `coretypes/configs.py`, `data/arrays.py`, `evaluation/runs.py`, `evaluation/evaluate.py`, `baselines/_shared.py`, `workflows/plot.py`, `workflows/train.py`, `workflows/report.py`, `cli.py`, `benchmarks/{averaging,dispersion_split,sliced}.py`, `tests/_run_config.py`.

**Interfaces — consumes:** Task 1. **Produces:**

```python
class Sample(NamedTuple):
    raw: RawEvents              # physical units, original row order
    standardized: RawEvents     # what the networks see, original row order
    scale: Scale                # (0.0, 1.0) per column for a Gaussian
    splits: DatasetSplits
    dataset: DatasetName
    variables: tuple[str, ...]
    gaussian_params: GaussianParams | None = None
def sample_from_events(raw, variables, *, batch_size: int, data_seed: int) -> Sample
def load_sample(config: RunConfig, run_dir: Path) -> Sample
EVENTS_FILE: Final = "events.npz"
def save_events(run_dir: Path, raw: RawEvents) -> Path
def load_events(run_dir: Path) -> RawEvents
# evaluation/runs.py
def load_splits(config: RunConfig, run_dir: Path) -> DatasetSplits
```

- [ ] **Step 1: Write the failing tests**
  - `RunConfig` with `dataset="arrays"` needs `variables` and refuses `gaussian_params`; the existing jets and Gaussian rules still hold.
  - `save_events` then `load_events` returns equal arrays; without truth the file has no `z_truth` key and the field is `None`.
  - `load_sample` on an `arrays` config rebuilds splits equal to `sample_from_events` on the same input, for 600 nature and 901 MC events.
  - A run directory with no `events.npz` raises `FileNotFoundError` naming the file.
  - `deconvolve train --dataset arrays`, `uncertainty run --dataset arrays` and `uncertainty freeze --dataset arrays` each exit 2 with `dcv.unfold` in the output; so does `dataset = "arrays"` under `[train]` in `deconvolve.toml`.
- [ ] **Step 2: Run** `uv run --locked pytest tests/test_sample.py tests/test_run_config.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** `load_sample` is the only place that turns a config back into events. `load_splits`, `load_populations(config, run_dir)`, `_plot_run` and the `--load-run` path all call it. One Typer callback on both `--dataset` declarations does the refusing. `run_config_dict(dataset="arrays")` fills in `variables`.
- [ ] **Step 4: Update callers and stubs**: the three benchmarks, and tests that patch `_prepare_gaussian` or `load_splits`.
- [ ] **Step 5: Run** `just validate`. Expected: PASS.
- [ ] **Step 6: Commit** `feat(data): runs that carry their own events`

### Task 3: Separate fitting from writing a run

**Files:** Create `workflows/fitting.py`, `tests/test_fitting.py`. Modify `workflows/train.py`, `training/engine.py`, `workflows/__init__.py`.

**Interfaces — consumes:** `Sample`. **Produces:**

```python
class TrainSettings(NamedTuple):
    hidden_units: int = 64; n_layers: int = 2; n_epochs: int = 100
    batch_size: int = 1024; n_disc_steps: int = 5
    lr_g: float = 3e-5; lr_d: float = 1e-4
    lambda_dispersion: float | None = None
    objective: Objective = Objective.bce
    seed: int | None = None; data_seed: int = 42

class Fitted(NamedTuple):
    result: TrainResult
    history: dict[str, list[float]]     # with val_mmd_particle when there is truth
    config: RunConfig                   # complete; origins is None

def fit(sample: Sample, settings: TrainSettings, *, log_every: int = 1,
        on_epoch: Callable[[int], None] | None = None) -> Fitted
def write_run(fitted: Fitted, sample: Sample, run_dir: Path | None = None) -> Path
# engine.train gains: on_epoch: Callable[[int], None] | None = None  (epochs done, 1-based)
```

- [ ] **Step 1: Write the failing tests**
  - `fit` on 2 epochs calls `on_epoch` with `[1, 2]`, and gives weights identical to a fit without it.
  - `fitted.config.lambda_dispersion` is `0.015` for bce and `0.5` for wasserstein when the setting is `None`.
  - Without truth, `history` has no `val_mmd_particle` and `mmd_sigmas_particle` is `()`.
  - `write_run` on an `arrays` sample writes `events.npz`; on a Gaussian sample it does not.
  - `test_settings_match_the_train_command`: every field's default equals the parameter default of `cli.train_command`, by `inspect.signature`.
- [ ] **Step 2: Run** `uv run --locked pytest tests/test_fitting.py`. Expected: FAIL on import.
- [ ] **Step 3: Implement.** Move `_finish_run`, `_particle_curve`, `_save_run` and `_new_run_dir` into `fitting.py`. `_pipeline` builds a `Sample`, calls `fit`, sets `origins` with `msgspec.structs.replace`, and calls `write_run`. When `on_epoch` is `None` the traced program must not change: add the second `jax.debug.callback` only when it is given.
- [ ] **Step 4: Run** `just validate`. Expected: PASS, with `config.json` still written last.
- [ ] **Step 5: Compare with the start of the branch.** Train the same tiny Gaussian run (2 epochs, `--seed 0`, 2,000 events) at 401a99d and here, and compare `history.npz` and the generator's weights with `np.array_equal`. Expected: equal.
- [ ] **Step 6: Commit** `refactor(workflows): separate fitting from writing the run`

### Task 4: Baselines in memory, and one error for missing truth

**Files:** Modify `coretypes/events.py`, `baselines/{_shared,ibu,omnifold_host,__init__}.py`, `evaluation/evaluate.py`, `workflows/{plot,report,train}.py`, `cli.py`. Test: `tests/test_ibu.py`, `tests/test_omnifold.py`, `tests/test_missing_truth.py` (new).

**Interfaces — produces:**

```python
class MissingTruthError(ValueError): ...     # coretypes/events.py
# "This needs `z_truth`, and this run has none. Without truth you can train,
#  and use the weights and the losses and selection figures."
def check_truth(config: RunConfig, run_dir: Path) -> None    # data/sample.py; reads only the npz index
def fit_ibu(data: UnfoldingPopulations, variables: Sequence[str], *,
            n_iterations: int, purity_threshold: STANDARD_PRECISION) -> IBUResult
def write_ibu(run_dir: Path, result: IBUResult) -> dict[str, Any]     # returns the metrics mapping
def read_ibu(run_dir: Path, variables: Sequence[str]) -> IBUResult | None
class OmniFoldResult(NamedTuple):
    weights: EventArray; metrics: dict[str, Any]
def fit_omnifold(data, variables, *, n_iterations: int, n_epochs: int, batch_size: int,
                 out_dir: Path | None = None) -> OmniFoldResult      # None: a temporary directory
def write_omnifold(run_dir: Path, result: OmniFoldResult) -> None
def read_omnifold(run_dir: Path) -> OmniFoldResult | None
def score_run(g: DeconvolveModel, sample: Sample) -> dict[str, Any]   # evaluation/evaluate.py
```

- [ ] **Step 1: Write the failing tests**
  - `fit_ibu` and `fit_omnifold` (stubbed `unfold`) return the metrics that `evaluate_single` writes for the same run; `write_*` then `read_*` round trips.
  - With no truth, `fit_omnifold` raises `MissingTruthError` and a stub that records calls to `omnifold_host.unfold` stays empty.
  - On a truthless `arrays` run, `evaluate`, `plot`, `report`, `baseline ibu` and `baseline omnifold` each exit 2 with `z_truth` in the output and no traceback, and leave the files in the directory unchanged.
- [ ] **Step 2: Run** the three test files. Expected: FAIL.
- [ ] **Step 3: Implement.** `Populations.require_truth` raises the new error. `evaluate_single` in each baseline becomes: cached check, `check_truth`, load, `fit_*`, `write_*`, render. The CLI commands translate `MissingTruthError` to `typer.BadParameter` through one context manager. In a directory of runs, `apply_to_runs` keeps logging a failed run and moving on.
- [ ] **Step 4: Run** `just validate`. Expected: PASS.
- [ ] **Step 5: Commit** `refactor(baselines): fit in memory, and check for truth first`

### Task 5: Describing observables

**Files:** Create `coretypes/observables.py`, `tests/test_observables.py`. Modify `coretypes/{constants,types,__init__}.py`, `evaluation/plotting.py`, `workflows/{train,plot,report}.py`, `reporting/report.py`.

**Interfaces — produces:**

```python
class Observable(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    title: str | None = None; symbol: str | None = None
    xlim: tuple[float, float] | None = None; bins: int | None = None
OBSERVABLES_FILE: Final = "observables.json"
def write_observables(run_dir, observables: Mapping[str, Observable]) -> Path
def read_observables(run_dir) -> dict[str, Observable]        # {} when there is no file
def describe(sample_dataset: DatasetName, variables: Sequence[str],
             given: Mapping[str, Observable]) -> dict[str, Observable]
def latex_text(value: str, /) -> str       # moved here from reporting/report.py, re-exported there
```

`VarInfo` becomes `title: str`, `symbol: str`, `xlim: tuple[float, float] | None`, `bins: int`, `mu: float`, `sigma: float`. `JetVarInfo` goes; `JET_OBS` holds `Observable`s with `bins=20`, today's number.

- [ ] **Step 1: Write the failing tests**
  - `describe`: a jets run starts from `JET_OBS` and a given field overrides only that field; an `arrays` run starts from nothing, **including for a column named `m`**; an unknown key raises `ValueError` matching `r"'mass'.*m, w"`.
  - `Observable(xlim=(1, 1))`, a non-finite limit and `bins=0` each raise `ValueError`.
  - Panel for an `arrays` run: no description gives 50 bins over the joint range of both samples in physical units, and the variable's name as title and axis label; `xlim` and `bins` are honoured.
  - An `arrays` run with columns `("w", "m")` draws and tabulates them in that order with those labels; the report contains neither `Jet Mass` nor a jet group heading.
  - A variable called `jet_mass` appears as `jet\_mass` in the report source.
  - Editing `observables.json` makes `_stale_figures` report `observables.json changed`.
- [ ] **Step 2: Run** `uv run --locked pytest tests/test_observables.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** `render` resolves the descriptions once, and passes symbols and the display order to the table and config-cell helpers, so nothing below it looks up `JET_OBS` or `display_order` by name alone. A Gaussian run without descriptions keeps `var_info=None` and today's figure. Add `observables.json` to `figure_inputs`.
- [ ] **Step 4: Run** `just validate`. Expected: PASS, with existing jets and Gaussian figure tests changed only in field names.
- [ ] **Step 5: Commit** `feat(plots): describe any observable, not only the jets`

### Task 6: Figures as objects, with or without LaTeX

**Files:** Create `api/__init__.py` (docstring only for now), `api/plots.py`, `instrumentation/settings.py`, `tests/test_plot_objects.py`. Modify `evaluation/plotting.py`, `evaluation/__init__.py`, `tests/conftest.py`.

**Interfaces — produces:**

```python
# instrumentation/settings.py
class Settings(NamedTuple):
    progress: bool = True; log_level: str = "warning"
    latex: bool | Literal["auto"] = "auto"; timing: bool = True
def current() -> Settings
def replace_current(settings: Settings) -> Settings      # returns the previous one
# evaluation/plotting.py
def style(latex: bool | None = None) -> ContextManager[None]     # None: resolve current().latex
def uses_latex(*, png: bool = False) -> bool     # resolves current().latex
def level_figures(sample_test: Populations, weights: EventArray, level: Literal["detector", "particle"],
                  var_info, baselines, variables) -> list[Figure]
def loss_figure(history, objective) -> Figure
def selection_figure(history, best_epoch) -> Figure
# api/plots.py
class Plot:
    figures: tuple[Figure, ...]
    def save(self, path: str | Path) -> Path
    def _repr_png_(self) -> bytes
```

- [ ] **Step 1: Write the failing tests**
  - `Plot` of one and of two pages: `_repr_png_()` starts with `b"\x89PNG"`, and two pages are taller than one.
  - `save("a.pdf")` writes one page per figure; `save("a.png")` one stacked image; `save("a.svg")` works for one figure and raises `ValueError` for two.
  - With `shutil.which` patched to find no `latex`: `"auto"` draws, no text on the figure contains `\textsc`, the legend reads `Deconvolve`, the math font is `stix`, and a variable called `jet_mass` reads `jet_mass`. `latex=True` raises `RuntimeError` matching `r"LaTeX.*not"`.
  - With `latex` but no `dvipng`: `uses_latex()` is true and `uses_latex(png=True)` is false under `"auto"`.
  - With LaTeX (skipped under `_NO_TEX`): the legend label is still `\textsc{Deconvolve}`.
  - The caller's `rcParams` are the same after drawing, displaying and saving, also when drawing raises.
- [ ] **Step 2: Run** `uv run --locked pytest tests/test_plot_objects.py tests/test_plot_style.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** Split each `plot_*` function into a builder that returns figures and a thin saver with today's signature. Without LaTeX, the style sets `text.usetex` false, `font.serif` to `["STIXGeneral"]` and `mathtext.fontset` to `"stix"`; method names are plain and names are not escaped. `"auto"` needs `latex` for a PDF in a run directory, and `dvipng` as well for a `Plot`, which has to become a PNG: Matplotlib 3.8.4, our floor, fails without it, though 3.11.2 does not (both checked). `Plot` remembers whether it was drawn with LaTeX and renders under the same style, since Matplotlib reads part of it at save time. Stack pages with `matplotlib.image.imread` and `imsave`, padding widths with white. `conftest.py` drops its `usetex` patch, which the fallback makes unnecessary.
- [ ] **Step 4: Look at the result.** Render a six-variable two-page figure both ways and view the PNGs. Expected: no overlapping text, legend clear of the histogram.
- [ ] **Step 5: Run** `just validate`, then **commit** `feat(plots): figures that display in a notebook and work without LaTeX`

### Task 7: `Config`, isolated timing and progress

**Files:** Create `instrumentation/progress.py`, `tests/test_settings.py`, `tests/test_progress.py`. Modify `instrumentation/{settings,timing,__init__}.py`, `pyproject.toml`, `uv.lock`.

**Interfaces — produces:**

```python
class Config(ContextDecorator):                  # instrumentation/settings.py
    def __init__(self, *, progress: bool = ..., log_level: str = ..., latex: bool | Literal["auto"] = ...,
                 timing: bool = ...) -> None     # only the options given are changed
    @classmethod
    def set(cls, *, <same options>) -> None
@contextmanager
def session() -> Generator[Recorder]             # what every API call runs inside
# instrumentation/timing.py
Recorder                                          # `_Recorder`, now public
@contextmanager
def isolated(active: bool, recorder: Recorder | None = None) -> Generator[Recorder | None]
# write(..., recorder: Recorder | None = None): defaults to the global one
# instrumentation/progress.py
@contextmanager
def epoch_progress(total: int, *, enabled: bool) -> Generator[Callable[[int], None] | None]
```

- [ ] **Step 1: Write the failing tests**
  - `Config`: `set` persists; `with` restores; nesting restores what each scope found; it restores after an exception; `Config(progress=False)` alone, and decorating a function without calling it, leave `current()` unchanged; a decorated recursive function restores; an unknown option raises `TypeError`; `log_level="loud"` and `latex="maybe"` raise `ValueError`.
  - `session` restores the `deconvolve` logger's level and handlers, and never changes `logging.root`. At `log_level="info"` with no handlers configured, an info message reaches stderr once.
  - `isolated`: phases recorded inside do not reach the outer recorder, and the outer one is back afterwards, also after an exception.
  - `epoch_progress`: disabled gives `None`; a console that is neither terminal nor Jupyter gives `None`; a terminal console draws with Rich; in Jupyter (`is_jupyter` and `display` stubbed) `display` is called once with `display_id=True`, the last `update` shows 100%, and no warning about `ipywidgets` is raised.
- [ ] **Step 2: Run** both files. Expected: FAIL.
- [ ] **Step 3: Implement.** Jupyter uses `Progress(auto_refresh=False)`, never started. Redraw at most ten times a second and always on the last epoch. Add a stream handler to the `deconvolve` logger only when `hasHandlers()` is false. Add `rich` to `dependencies` with the floor uv resolves, then `uv lock`.
- [ ] **Step 4: Check in a real kernel** with `jupyter_client`, as in the spec: a two-epoch `fit` with `epoch_progress` sends one `display_data`, at least one `update_display_data`, and nothing on stderr.
- [ ] **Step 5: Run** `just validate`, then **commit** `feat(instrumentation): scoped settings and a progress bar`

### Task 8: `unfold` and the result

**Files:** Create `api/unfolding.py`, `tests/test_api.py`. Modify `api/__init__.py`.

**Interfaces — consumes:** Tasks 1 to 7. **Produces:**

```python
def unfold(z_gen, x_sim, x_data, *, z_truth=None, variables: Sequence[str] | None = None,
    n_layers=2, hidden_units=64, n_epochs=100, batch_size=1024, n_disc_steps=5, lr_g=3e-5, lr_d=1e-4,
    lambda_dispersion: float | None = None, objective: Objective | str = "bce",
    seed: int | None = None, data_seed=42) -> Unfolding
class Baseline(NamedTuple):
    weights: EventArray          # OmniFold: (n_test,); IBU: (n_features, n_test)
    metrics: dict[str, Any]
class Unfolding:
    weights; metrics; history; best_epoch; seed; config; generator     # read-only properties
    def weights_for(self, z: object) -> EventArray
    def plot(self, kind: Literal["detector", "particle", "losses", "selection"] | None = None, *,
             observables: Mapping[str, Observable] | None = None) -> Plot
    def ibu(self, *, n_iterations: int = 10, purity_threshold: float = ...) -> Baseline
    def omnifold(self, *, n_iterations: int = ..., n_epochs: int = ..., batch_size: int = ...) -> Baseline
```

- [ ] **Step 1: Write the failing tests**, sharing one module-scoped two-epoch fit

```python
def test_weights_follow_the_input_order(result, arrays):
    assert result.weights.shape == (len(arrays["z_gen"]),)
    assert float(result.weights.mean()) == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(
        result.weights_for(arrays["z_gen"][::-1]), result.weights[::-1], rtol=1e-5)

def test_it_is_the_same_path_as_the_jets(jet_cache):
    raw = load_jet_events(_N, jet_cache, ("m", "w"), mc_ratio=1.0)
    ours = unfold(*raw[:3], z_truth=raw.z_truth, variables=["m", "w"], **SMALL)
    # against `fit` on `load_jet_dataset`'s splits, same settings and seeds
    np.testing.assert_array_equal(ours.weights, theirs)
```

  - The signature's defaults equal `TrainSettings`' defaults; `objective="nope"` raises `ValueError` listing the choices; `n_epochs=0` and a negative learning rate raise `ValueError` naming the argument.
  - `DECONVOLVE_TRAIN_N_EPOCHS=7` and a `deconvolve.toml` in the working directory change nothing.
  - `unfold` leaves the working directory empty, prints nothing when it is not a terminal, and leaves `logging.root` as it was.
  - `repr(result)` shows both event counts, the observables, the selected epoch (counted from 1) and the effective sample size, and computes no metrics (`score_run` patched to raise).
  - No truth: `weights`, `history`, `plot("losses")`, `plot("selection")` work; `metrics`, `plot()`, `plot("detector")`, `plot("particle")`, `ibu()`, `omnifold()` raise `MissingTruthError`.
  - After `ibu()` and a stubbed `omnifold()`, `plot("detector")`'s legend includes both. `plot("nope")` raises `ValueError` listing the four kinds.
  - `weights_for` rejects the wrong number of features and does not need more than one event.
- [ ] **Step 2: Run** `uv run --locked pytest tests/test_api.py`. Expected: FAIL on import.
- [ ] **Step 3: Implement.** `Unfolding` holds a `Fitted` and a `Sample`. `metrics` is `score_run`, cached. `weights_for` divides by the same mean as `weights`, so the two share a scale. The docstrings of `weights`, `metrics` and `Baseline` say which events each covers, as in the spec. Every public call runs inside `session()`.
- [ ] **Step 4: Run** `just validate`, then **commit** `feat(api): unfold arrays from Python`

### Task 9: `save`, `load` and `report`

**Files:** Modify `api/unfolding.py`, `workflows/{fitting,train}.py`. Create `tests/test_api_runs.py`.

**Interfaces — produces:**

```python
def load(run_dir: str | Path) -> Unfolding
# on Unfolding
def save(self, path: str | Path | None = None, *, plots: bool = True,
         observables: Mapping[str, Observable] | None = None) -> Path
def report(self, *, observables: Mapping[str, Observable] | None = None) -> Path
```

- [ ] **Step 1: Write the failing tests**
  - Round trip: `load(result.save(p))` has equal `weights`, `metrics`, `history` and `config`; `deconvolve evaluate --force p` leaves `metrics.json` byte-identical.
  - `save()` with no path creates `runs/` + a name matching `^\d{4}-\d{2}-\d{2}T\d{6}Z(-\d+)?$`; a directory that already holds a run raises `FileExistsError`.
  - The files from `save()` equal those from `deconvolve train` on a Gaussian of the same size, plus only `artifacts/events.npz`.
  - `plots=False` writes no PDFs, and `deconvolve plot` then draws them.
  - Two results, saved after both fits: each directory has its own `timings.json`, `history.npz` and generator. Under `Config(timing=False)`, no `timings.json`.
  - A baseline run before `save` is in the directory and comes back from `load`.
  - Observables given to `save` reach `deconvolve plot` and `load(...).plot()`; `plot(observables=...)` writes nothing.
  - No truth: `save()` writes everything except `metrics.json`, `detector_level.pdf` and `particle_level.pdf`, and logs that at info level; it loads back; `report()` raises `MissingTruthError` before creating a directory.
  - `load` on a CLI Gaussian run gives weights in the generated order. Reading its `history` and `config` does not rebuild the data (`load_sample` patched to raise). Saving it elsewhere copies it, and `load` on a directory that is not a run raises `FileNotFoundError`.
  - `report()` (skipped under `_NO_TEX`): saves an unsaved result, returns an existing `report.pdf`, and after a later `ibu()` a second `report()` includes IBU.
- [ ] **Step 2: Run** `uv run --locked pytest tests/test_api_runs.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** `save` uses `write_run` and the drawing function `deconvolve train` uses. `load` reads the config at once and everything else on first use. A loaded result saves by copying its directory, then writing whatever was added since. `report` saves if needed (`plots=False`), writes any new baselines and observables into the directory, then calls `report_run`, which redraws what is stale. Each `Unfolding` keeps the `Recorder` from its own fit.
- [ ] **Step 4: Run** `just validate`, then **commit** `feat(api): save, load and report from Python`

### Task 10: Built-in samples and the package root

**Files:** Create `api/datasets.py`, `tests/test_api_root.py`. Modify `deconvolve/__init__.py`, `__main__.py`, `api/__init__.py`.

**Interfaces — produces:**

```python
class EventArrays(TypedDict): z_gen; x_sim; x_data; z_truth; variables: list[str]
def gaussian(config: str | Path | None = None, *, n_samples=500_000, mc_ratio=1.0, seed=42) -> EventArrays
def jets(variables: Sequence[str] | None = None, *, n_samples=500_000, mc_ratio=1.0) -> EventArrays
JET_OBSERVABLES: Final[Mapping[str, Observable]]
```

- [ ] **Step 1: Write the failing tests**
  - `deconvolve.__all__` is exactly `Config`, `Observable`, `Unfolding`, `datasets`, `load`, `unfold`.
  - `dcv.unfold(**dcv.datasets.gaussian(n_samples=600), n_epochs=2, hidden_units=4)` works. With no `config`, it is the quickstart's toy: generated mean 0.5 and width 0.9, truth mean 0 and width 1.
  - `dcv.datasets.jets(["m", "w"], ...)` on the synthetic cache returns physical values. An unknown name raises `ValueError`.
  - In a subprocess: `deconvolve --help` works through the console script, and `import deconvolve` leaves the root logger without handlers.
- [ ] **Step 2: Run**; expected: FAIL. **Step 3: Implement.** `from deconvolve import cli` still works, as a submodule import; three test files use it. Replace the root docstring's "Import the submodule needed" with the API.
- [ ] **Step 4: Run** `just validate`, then **commit** `feat(api)!: make the package root the Python API`

### Task 11: Documentation

**Files:** Create `docs/user-guide/python.md`, `tests/test_python_docs.py`. Modify `zensical.toml`, `docs/getting-started/quickstart.md`, `docs/user-guide/reporting.md`, `README.md`, `CLAUDE.md` (the `runs.py` row of its table), `notes/agent/{structure,data-model,reporting,timing}.md`.

- [ ] **Step 1: Write the failing test.** It runs every `python` block of `docs/user-guide/python.md` in order, in one namespace and a temporary directory, with `toy_arrays()` supplied and `unfold`'s size limited to 2 epochs and 4 units. Blocks marked `<!-- no-run -->` (OmniFold, jets, report) are only compiled.
- [ ] **Step 2: Write the page**: arrays to weights to figure in the first block; then settings and reuse through `**settings`; `Config`; figures and `Observable`; baselines; saving, loading and the shell; data without truth; built-in samples; and the spec's "Limits to document". State which events `weights` and `metrics` cover, and that metrics are in standardized units.
- [ ] **Step 3: Update the rest**: a Python tab beside the shell steps in the quickstart, a short README example, the nav entry "Python and Notebooks", and the four notes.
- [ ] **Step 4: Run** `just validate` and `just doc-build`. Expected: PASS, no strict-mode warnings.
- [ ] **Step 5: Use it as a reader would.** Run the page's first block and `result.plot()` in a real kernel and view the PNG.
- [ ] **Step 6: Commit** `docs: Python and notebooks`
