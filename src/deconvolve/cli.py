from __future__ import annotations

import logging
import math
import os
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, override

import typer
from typer.core import TyperGroup, TyperOption

from .baselines import DEFAULT_BATCH_SIZE as OMNIFOLD_BATCH_SIZE
from .baselines import DEFAULT_N_EPOCHS as OMNIFOLD_N_EPOCHS
from .baselines import DEFAULT_N_ITERATIONS as OMNIFOLD_N_ITERATIONS
from .baselines import ibu_evaluate_runs, omnifold_evaluate_runs
from .config import ConfigError, default_map, discover, load, origins_for
from .config.show import render
from .config.spec import build_spec
from .coretypes import (
    DEFAULT_LAMBDA_DISPERSION,
    DEFAULT_PURITY_THRESHOLD,
    POISON_SENTINEL,
    STD_PREC,
    SUBSTRUCTURE_VARIABLES,
    DatasetName,
    LogLevel,
    MissingTruthError,
    Objective,
    Resample,
    mc_sample_count,
)
from .evaluation import evaluate_runs
from .instrumentation import configure_logging
from .uncertainty import DesignSpec, collect, freeze_design, load_frozen, run_cell
from .workflows import plot_runs, report_run, run, run_leakage_check

if TYPE_CHECKING:
    from collections.abc import Generator
    from logging import Logger
    from typing import Any, Final, LiteralString

    from typer._click.core import Command, Context, ParameterSource

    from .config import Resolved
    from .config.spec import CommandSpec

logger: Logger = logging.getLogger(name=__name__)


def _gate_autoenv(command: Command, spec: CommandSpec | None, /) -> None:
    """Give an environment variable only to options the config files may set.

    Layer 4 is the same key set as layers 2-3, not every option Click could
    derive a name for: `--force` should be typed each time, not inherited
    from a shell profile, for the same reason `NOT_LAYERABLE` keeps it out of
    `deconvolve.toml`. A command outside the spec (`FROZEN_COMMANDS`) gets no
    variables at all, so `uncertainty run --help` does not advertise
    `DECONVOLVE_UNCERTAINTY_RUN_N_EPOCHS` that `_resolve_cell_settings` would
    then ignore. (Positional arguments such as `run`'s `CELL` never read the
    environment in Typer, gated or not.) Derived from the spec rather than
    marked per option, so the denylist stays the one list to maintain. Typer's own
    `--install-completion`/`--show-completion` are in no spec either, which is
    what keeps an exported `DECONVOLVE_INSTALL_COMPLETION` from firing on
    every invocation.
    """
    # No spec means nothing is layerable, here and in every subcommand.
    options: dict[str, Any] = spec.options if spec is not None else {}
    children: dict[str, CommandSpec] = spec.children if spec is not None else {}
    for param in command.params:
        if isinstance(param, TyperOption) and param.name is not None:
            param.allow_from_autoenv = param.name in options
    if isinstance(command, TyperGroup):
        for name, child in command.commands.items():
            _gate_autoenv(child, children.get(name))


class _GatedGroup(TyperGroup):
    """The root group, gating every option's variable before anything parses.

    Not the root callback: the root's own options, completion flags included,
    are read from the environment while the root context is being built,
    before that callback runs, and `deconvolve --help` never reaches it at all.
    """

    @override
    def make_context(
        self,
        info_name: str | None,
        args: list[str],
        parent: Context | None = None,
        **extra: object,
    ) -> Context:
        _gate_autoenv(self, _spec())
        return super().make_context(info_name, args, parent, **extra)


baseline_app: typer.Typer = typer.Typer(rich_markup_mode="rich", no_args_is_help=True)
uncertainty_app: typer.Typer = typer.Typer(
    rich_markup_mode="rich", no_args_is_help=True
)
config_app: typer.Typer = typer.Typer(rich_markup_mode="rich", no_args_is_help=True)

# Layer 4. Click derives each option's variable from the command path, so
# `train --n-epochs` reads `DECONVOLVE_TRAIN_N_EPOCHS` and the root
# `--log-level` reads `DECONVOLVE_LOG_LEVEL`; `_gate_autoenv` narrows this to
# the options the config files may also set.
ENVVAR_PREFIX: Final[LiteralString] = "DECONVOLVE"

app: typer.Typer = typer.Typer(
    rich_markup_mode="rich",
    no_args_is_help=True,
    cls=_GatedGroup,
    context_settings={"auto_envvar_prefix": ENVVAR_PREFIX},
)
app.add_typer(
    typer_instance=baseline_app, name="baseline", help="Run comparison baselines."
)
app.add_typer(
    typer_instance=uncertainty_app,
    name="uncertainty",
    help="Bootstrap x seed variance decomposition.",
)
app.add_typer(
    typer_instance=config_app,
    name="config",
    help="Inspect the resolved configuration stack.",
)


@cache
def _spec() -> CommandSpec:
    """Built once per process, after every command has registered itself."""
    return build_spec(app)


def _resolve_once(ctx: typer.Context, /) -> Resolved | None:
    """Resolve the config stack exactly once per invocation, and stash it.

    `train`, `uncertainty freeze` and `config show` each need the `Resolved`
    object itself, not just the merged `default_map` Click computes from it
    (to report provenance, or to render the table). They used to re-resolve
    independently, which meant a second, redundant filesystem walk and --
    worse -- a real chance that `ctx.get_parameter_source` (reflecting this
    walk) and the `Resolved` an `origins_for` lookup consulted (a *different*
    walk) disagreed about what the filesystem held, if a file appeared,
    disappeared, or an NFS attribute cache refreshed in between. Provenance
    that names the wrong file is worse than none, so every command now reads
    the single `Resolved` stashed here instead.

    A broken config file must not disable the one command whose job is to
    diagnose it, so `deconvolve config show` proceeds with no defaults and reports
    the stashed error itself. Every other command fails here.
    """
    try:
        resolved: Resolved = load(discover(Path.cwd(), os.environ), _spec())
    except ConfigError as error:
        ctx.meta["deconvolve.config_error"] = error
        if ctx.invoked_subcommand == "config":
            return None
        raise typer.BadParameter(str(object=error)) from error
    ctx.meta["deconvolve.resolved"] = resolved
    return resolved


@app.callback()
def configure(
    ctx: typer.Context,
    log_level: Annotated[
        LogLevel,
        typer.Option(
            "--log-level",
            "-L",
            case_sensitive=False,
            help="Application log level.",
        ),
    ] = LogLevel.info,
) -> None:
    # Assigned here rather than through `Typer(context_settings=)` so that
    # discovery is lazy: it walks the filesystem once, at invocation, not at
    # import. `coretypes/constants.py` resolving `DECONVOLVE_CACHE_DIR` at import is the
    # failure mode this avoids.
    #
    # Click then applies its own precedence to what we hand it:
    #   COMMANDLINE > ENVIRONMENT > DEFAULT_MAP > DEFAULT
    # which is layers 5, 4, 3-2, 1. It also casts these values through each
    # parameter's declared type and enforces each parameter's constraints, so
    # `n-epochs = -5` from a file is rejected by the existing `min=1`.
    resolved: Resolved | None = _resolve_once(ctx)
    ctx.default_map = default_map(resolved) if resolved is not None else {}
    configure_logging(level=log_level.value)


def _canonical_variables(chosen: list[str] | None, /) -> tuple[str, ...]:
    """Fix the jet column order once, here, so nothing downstream has to guess.

    Repeated `--var` arrives as a list in whatever order it was typed. Sorting
    it into `SUBSTRUCTURE_VARIABLES` order means `--var w --var m` and
    `--var m --var w` describe the same run --- same columns, same cache key,
    same `config.json` --- rather than two runs that differ only in a permutation
    nobody chose.
    """
    if not chosen:
        return SUBSTRUCTURE_VARIABLES
    wanted: set[str] = set(chosen)
    return tuple(v for v in SUBSTRUCTURE_VARIABLES if v in wanted) + tuple(
        # Unknown names pass through in order so `load_jet_dataset` is the one
        # place that reports them, with the list of what it does accept.
        v
        for v in dict.fromkeys(chosen)
        if v not in SUBSTRUCTURE_VARIABLES
    )


def _check_mc_ratio(value: float | None) -> float | None:
    """Reject a ratio that is not finite and positive, from any config layer."""
    # Written so that NaN, which fails every comparison, is refused too.
    if value is None or 0 < value < math.inf:
        return value
    raise typer.BadParameter("must be a finite number above 0")


_MC_RATIO: Any = typer.Option(
    "--mc-ratio",
    callback=_check_mc_ratio,
    help="MC events per nature event. The MC count is n-samples times this, rounded.",
)


@contextmanager
def _needs_truth() -> Generator[None]:
    """Report a run without `z_truth` as a usage error, not a traceback."""
    try:
        yield
    except MissingTruthError as error:
        raise typer.BadParameter(str(object=error)) from error


def _generated(dataset: DatasetName | None) -> DatasetName | None:
    """Refuse the one dataset a command cannot make for itself."""
    if dataset == DatasetName.arrays:
        raise typer.BadParameter(
            "your own arrays are unfolded from Python, with dcv.unfold(...); "
            "every other command works on the run it saves"
        )
    return dataset


@app.command(name="train")
@_needs_truth()
def train_command(
    batch_size: Annotated[int, typer.Option("--batch-size", "-b", min=1)] = 1024,
    n_samples: Annotated[
        int, typer.Option("--n-samples", "-n", min=1, help="Number of nature events.")
    ] = 500_000,
    mc_ratio: Annotated[float, _MC_RATIO] = 1.0,
    config: Annotated[Path | None, typer.Option()] = None,
    dataset: Annotated[
        DatasetName, typer.Option("--dataset", "-D", callback=_generated)
    ] = DatasetName.gaussian,
    variable: Annotated[list[str] | None, typer.Option("--var", "-v")] = None,
    load_run: Annotated[Path | None, typer.Option("--load-run", "-r")] = None,
    hidden_units: Annotated[int, typer.Option("--hidden-units", "-u", min=1)] = 64,
    n_layers: Annotated[int, typer.Option("--n-layers", "-l", min=1)] = 2,
    n_epochs: Annotated[int, typer.Option("--n-epochs", "-e", min=1)] = 100,
    n_disc_steps: Annotated[int, typer.Option("--n-disc-steps", "-k", min=1)] = 5,
    lr_g: Annotated[float, typer.Option(min=0.0)] = 3e-5,
    lr_d: Annotated[float, typer.Option(min=0.0)] = 1e-4,
    lambda_dispersion: Annotated[
        float | None,
        typer.Option(
            min=0.0,
            help=(
                "Penalty on variance of g's weights: a prior on response "
                "non-universality. 0 if the response is universal (closure "
                "tests, toys). Default: 0.015 under bce, 0.5 under wasserstein."
            ),
        ),
    ] = None,
    objective: Annotated[
        Objective,
        typer.Option(
            help="bce (Jensen-Shannon) or wasserstein (penalized critic, experimental)."
        ),
    ] = Objective.bce,
    log_every: Annotated[int, typer.Option(min=1, help="Log every N epochs.")] = 1,
    plots: Annotated[bool, typer.Option(help="Draw plots. Metrics still run.")] = True,
    run_dir: Annotated[
        Path | None,
        typer.Option(help="Where to save this run. Default: timestamp under runs/."),
    ] = None,
    seed: Annotated[int | None, typer.Option()] = None,
    data_seed: Annotated[int, typer.Option()] = 42,
    *,
    ctx: typer.Context,
) -> None:
    resolved: Resolved = ctx.meta["deconvolve.resolved"]
    run(
        batch_size,
        n_samples,
        config,
        dataset,
        _canonical_variables(variable),
        load_run,
        hidden_units,
        n_layers,
        seed,
        data_seed,
        mc_ratio=mc_ratio,
        n_epochs=n_epochs,
        n_disc_steps=n_disc_steps,
        lr_g=lr_g,
        lr_d=lr_d,
        lambda_dispersion=(
            DEFAULT_LAMBDA_DISPERSION[objective]
            if lambda_dispersion is None
            else lambda_dispersion
        ),
        log_every=log_every,
        plots=plots,
        run_dir=run_dir,
        objective=objective,
        origins=origins_for(
            ctx,
            resolved,
            path=("train",),
            names=sorted(_spec().children["train"].options),
        ),
    )


@app.command(name="evaluate")
@_needs_truth()
def evaluate_command(
    run_dir: Annotated[
        Path,
        typer.Argument(help="Run, or directory of runs, to evaluate."),
    ],
    force: bool = False,
) -> None:
    evaluate_runs(run_dir, force)


@app.command(name="plot")
@_needs_truth()
def plot_command(
    run_dir: Annotated[
        Path,
        typer.Argument(help="Run, or directory of runs, to redraw the figures of."),
    ],
) -> None:
    """Redraw a run's figures, overlaying whichever baselines have run.

    `deconvolve report` does this by itself when a baseline has been added; use
    this to redraw after changing the plotting code. Nothing is retrained or
    rescored.
    """
    plot_runs(run_dir)


@app.command(name="report")
@_needs_truth()
def report_command(
    run_dir: Annotated[Path, typer.Argument(help="Run directory to report on.")],
    force: Annotated[
        bool,
        typer.Option("--force", help="Recompile even if report.pdf is up to date."),
    ] = False,
    compile_pdf: Annotated[
        bool,
        typer.Option(
            "--compile/--no-compile",
            help="Compile the LaTeX, or stop at artifacts/report.tex.",
        ),
    ] = True,
) -> None:
    """Compile a run directory into one PDF dossier.

    Redraws the figures first if a baseline or anything else they show has
    changed, and does nothing if the PDF is already up to date.
    """
    try:
        _ = report_run(run_dir, force=force, compile_pdf=compile_pdf)
    except FileNotFoundError as error:
        raise typer.BadParameter(str(object=error)) from error


@baseline_app.command(name="ibu")
@_needs_truth()
def ibu_command(
    run_dir: Annotated[
        Path, typer.Argument(help="Run directory to add the IBU baseline to.")
    ],
    force: bool = False,
    n_iterations: Annotated[int, typer.Option("--niter", "-i", min=1)] = 10,
    purity_threshold: float = float(DEFAULT_PURITY_THRESHOLD),
) -> None:
    ibu_evaluate_runs(
        run_dir,
        force,
        n_iterations,
        STD_PREC(purity_threshold),
    )


@baseline_app.command(name="omnifold")
@_needs_truth()
def omnifold_command(
    run_dir: Annotated[
        Path, typer.Argument(help="Run directory to add the OmniFold baseline to.")
    ],
    force: bool = False,
    n_iterations: Annotated[
        int, typer.Option("--niter", "-i", min=1)
    ] = OMNIFOLD_N_ITERATIONS,
    n_epochs: Annotated[
        int, typer.Option("--n-epochs", "-e", min=1)
    ] = OMNIFOLD_N_EPOCHS,
    batch_size: Annotated[
        int, typer.Option("--batch-size", "-b", min=1)
    ] = OMNIFOLD_BATCH_SIZE,
) -> None:
    """Run the OmniFold baseline in a quarantined TensorFlow subprocess.

    Needs `uv` on PATH. TensorFlow brings its own CUDA libraries, so no CUDA
    module is needed; if it finds no GPU it runs on the CPU, with a warning.
    """
    omnifold_evaluate_runs(run_dir, force, n_iterations, n_epochs, batch_size)


# The design options, one definition each: `uncertainty freeze` declares them
# with real defaults, `run` and `collect` with None for "as frozen". Typer copies
# an option before filling it in, so sharing the object is safe.
_N_DATASETS: Any = typer.Option("--n-datasets", "-B", min=2)
_N_SEEDS: Any = typer.Option("--n-seeds", "-S", min=2)
_N_EVAL: Any = typer.Option(min=1)
_DATASET: Any = typer.Option("--dataset", "-D", callback=_generated)
_VARIABLE: Any = typer.Option("--var", "-v")
_CONFIG: Any = typer.Option()
_BATCH_SIZE: Any = typer.Option("--batch-size", "-b", min=1)
_N_SAMPLES: Any = typer.Option("--n-samples", "-n", min=1)
_HIDDEN_UNITS: Any = typer.Option("--hidden-units", "-u", min=1)
_N_LAYERS: Any = typer.Option("--n-layers", "-l", min=1)
_N_EPOCHS: Any = typer.Option("--n-epochs", "-e", min=1)
_N_DISC_STEPS: Any = typer.Option("--n-disc-steps", "-k", min=1)
_LR_G: Any = typer.Option("--lr-g", min=0.0)
_LR_D: Any = typer.Option("--lr-d", min=0.0)
_LAMBDA_DISPERSION: Any = typer.Option("--lambda-dispersion", min=0.0)
_DATA_SEED: Any = typer.Option()
_INIT_SEED: Any = typer.Option()
_RESAMPLE: Any = typer.Option(
    help="Which samples the bootstrap resamples: both, data or mc."
)


def _check_evaluation_size(n_eval: int, n_samples: int, mc_ratio: float, /) -> None:
    """Refuse a design whose every cell would refuse to reserve its events.

    The evaluation set comes out of the MC, and some has to be left to train on.
    Checked at the freeze, on the login node, rather than once per submitted cell.
    """
    try:
        n_mc: int = mc_sample_count(n_samples, mc_ratio)
    except ValueError as error:
        raise typer.BadParameter(str(object=error)) from error
    if n_eval >= n_mc:
        raise typer.BadParameter(
            f"--n-eval {n_eval} must be below the {n_mc} MC events that "
            f"--n-samples {n_samples} and --mc-ratio {mc_ratio:g} give"
        )


@uncertainty_app.command(name="freeze")
def uncertainty_freeze_command(
    ctx: typer.Context,
    design_dir: Annotated[Path, typer.Argument(help="Design directory to freeze.")],
    force: Annotated[bool, typer.Option("--force")] = False,
    n_datasets: Annotated[int, _N_DATASETS] = 8,
    n_seeds: Annotated[int, _N_SEEDS] = 8,
    n_eval: Annotated[int, _N_EVAL] = 100_000,
    dataset: Annotated[DatasetName, _DATASET] = DatasetName.jets,
    variable: Annotated[list[str] | None, _VARIABLE] = None,
    config: Annotated[Path | None, _CONFIG] = None,
    batch_size: Annotated[int, _BATCH_SIZE] = 1024,
    n_samples: Annotated[int, _N_SAMPLES] = 500_000,
    mc_ratio: Annotated[float, _MC_RATIO] = 1.0,
    hidden_units: Annotated[int, _HIDDEN_UNITS] = 64,
    n_layers: Annotated[int, _N_LAYERS] = 2,
    n_epochs: Annotated[int, _N_EPOCHS] = 100,
    n_disc_steps: Annotated[int, _N_DISC_STEPS] = 5,
    lr_g: Annotated[float, _LR_G] = 3e-5,
    lr_d: Annotated[float, _LR_D] = 1e-4,
    lambda_dispersion: Annotated[float, _LAMBDA_DISPERSION] = 0.015,
    data_seed: Annotated[int, _DATA_SEED] = 42,
    init_seed: Annotated[int, _INIT_SEED] = 0,
    resample: Annotated[Resample, _RESAMPLE] = Resample.both,
) -> None:
    """Fix the settings for a variance design before its cells are submitted.

    Run once, on the login node, between creating the design directory and
    submitting the array. Cells read this file instead of the config layers, so
    editing `deconvolve.toml` mid-array cannot split a design.
    """
    _check_evaluation_size(n_eval, n_samples, mc_ratio)
    names: tuple[str, ...] = tuple(
        sorted(_spec().children["uncertainty"].children["freeze"].options)
    )
    values: dict[str, Any] = {
        "n_datasets": n_datasets,
        "n_seeds": n_seeds,
        "n_eval": n_eval,
        "dataset": dataset.value,
        "variable": list(_canonical_variables(variable)),
        "config": str(object=config) if config is not None else None,
        "batch_size": batch_size,
        "n_samples": n_samples,
        "mc_ratio": mc_ratio,
        "hidden_units": hidden_units,
        "n_layers": n_layers,
        "n_epochs": n_epochs,
        "n_disc_steps": n_disc_steps,
        "lr_g": lr_g,
        "lr_d": lr_d,
        "lambda_dispersion": lambda_dispersion,
        "data_seed": data_seed,
        "init_seed": init_seed,
        "resample": resample.value,
    }

    resolved: Resolved = ctx.meta["deconvolve.resolved"]
    try:
        path = freeze_design(
            design_dir,
            values,
            origins_for(ctx, resolved, ("uncertainty", "freeze"), names=names),
            force=force,
        )
    except FileExistsError as error:
        raise typer.BadParameter(str(object=error)) from error
    logger.info("Froze design settings to %s", path)


def _resolve_cell_settings(
    ctx: typer.Context, frozen: dict[str, Any]
) -> dict[str, Any]:
    """The frozen design's settings, overridden only by what was typed on this line.

    An explicit flag still wins over the frozen file, but nothing else does:
    not an environment variable, and not whatever `deconvolve.toml` currently says.
    Shared by `uncertainty run` and `uncertainty collect`: the intersection of
    `frozen` and `ctx.params` naturally narrows to whichever of the frozen
    keys that command actually declares as an option, so `collect` gets back
    only `n_datasets`/`n_seeds`/`data_seed`/`init_seed`.
    """

    def _from_commandline(name: str, /) -> bool:
        source: ParameterSource | None = ctx.get_parameter_source(name)
        return source is not None and source.name == "COMMANDLINE"

    return {
        name: (ctx.params[name] if _from_commandline(name) else frozen[name])
        for name in frozen
        if name in ctx.params
    }


def _require_complete(frozen: dict[str, Any], design_dir: Path, /) -> None:
    """Fail loudly, and legibly, at cell 0 rather than obscurely at cell 63.

    A `design.json` missing a key --- truncated, hand-edited, written by an
    older `freeze` --- must not let that key silently fall back to a bare
    code default a different cell might not share.
    """
    expected: frozenset[str] = frozenset(
        _spec().children["uncertainty"].children["freeze"].options
    )
    missing: frozenset[str] = expected.difference(frozen)
    if missing:
        raise typer.BadParameter(
            f"{design_dir / 'design.json'} is missing {sorted(missing)}; rerun "
            f"`deconvolve uncertainty freeze {design_dir}` to write a "
            f"complete file"
        )


@uncertainty_app.command(name="run")
def uncertainty_run_command(
    ctx: typer.Context,
    cell: Annotated[int, typer.Argument(help="Cell number to train.", min=0)],
    design_dir: Annotated[
        Path, typer.Argument(help="Design directory to read options from.")
    ],
    n_datasets: Annotated[int | None, _N_DATASETS] = None,
    n_seeds: Annotated[int | None, _N_SEEDS] = None,
    n_eval: Annotated[int | None, _N_EVAL] = None,
    dataset: Annotated[DatasetName | None, _DATASET] = None,
    variable: Annotated[list[str] | None, _VARIABLE] = None,
    config: Annotated[Path | None, _CONFIG] = None,
    batch_size: Annotated[int | None, _BATCH_SIZE] = None,
    n_samples: Annotated[int | None, _N_SAMPLES] = None,
    mc_ratio: Annotated[float | None, _MC_RATIO] = None,
    hidden_units: Annotated[int | None, _HIDDEN_UNITS] = None,
    n_layers: Annotated[int | None, _N_LAYERS] = None,
    n_epochs: Annotated[int | None, _N_EPOCHS] = None,
    n_disc_steps: Annotated[int | None, _N_DISC_STEPS] = None,
    lr_g: Annotated[float | None, _LR_G] = None,
    lr_d: Annotated[float | None, _LR_D] = None,
    lambda_dispersion: Annotated[float | None, _LAMBDA_DISPERSION] = None,
    data_seed: Annotated[int | None, _DATA_SEED] = None,
    init_seed: Annotated[int | None, _INIT_SEED] = None,
    resample: Annotated[Resample | None, _RESAMPLE] = None,
) -> None:
    """Train one (bootstrap dataset, init seed) cell of the design.

    Settings come from the design's frozen `design.json`, not from the config
    layers: an edited `deconvolve.toml` must not be able to change what cell 30 of a
    64-cell array measures. An explicit flag still wins.
    """
    # Every option below is read back out of `settings`, not by name: that is
    # what lets an explicit flag override one frozen value without the other
    # eighteen falling back to their bare code defaults. They still have to be
    # declared as parameters for Typer to parse and validate them. Adding a
    # twentieth option here also means adding it to `uncertainty_freeze_command`
    # --- and removing one from this tuple without also removing it there is the
    # silent way to break that pairing, not adding one.
    _ = (
        n_datasets,
        n_seeds,
        n_eval,
        dataset,
        variable,
        config,
        batch_size,
        n_samples,
        mc_ratio,
        hidden_units,
        n_layers,
        n_epochs,
        n_disc_steps,
        lr_g,
        lr_d,
        lambda_dispersion,
        data_seed,
        init_seed,
        resample,
    )

    try:
        frozen: dict[str, Any] = load_frozen(design_dir)
    except FileNotFoundError as error:
        raise typer.BadParameter(str(object=error)) from error
    _require_complete(frozen, design_dir)

    settings: dict[str, Any] = _resolve_cell_settings(ctx, frozen)
    config_setting: Any = settings["config"]

    _ = run_cell(
        cell,
        design_dir,
        DesignSpec(
            n_datasets=settings["n_datasets"],
            n_seeds=settings["n_seeds"],
            data_seed=settings["data_seed"],
            init_seed=settings["init_seed"],
        ),
        dataset=DatasetName(value=settings["dataset"]),
        variables=_canonical_variables(settings["variable"]),
        config=Path(config_setting) if config_setting is not None else None,
        n_samples=settings["n_samples"],
        mc_ratio=settings["mc_ratio"],
        n_eval=settings["n_eval"],
        batch_size=settings["batch_size"],
        hidden_units=settings["hidden_units"],
        n_layers=settings["n_layers"],
        n_epochs=settings["n_epochs"],
        n_disc_steps=settings["n_disc_steps"],
        lr_g=settings["lr_g"],
        lr_d=settings["lr_d"],
        lambda_dispersion=settings["lambda_dispersion"],
        resample=Resample(settings["resample"]),
    )


@uncertainty_app.command(name="collect")
def uncertainty_collect_command(
    ctx: typer.Context,
    design_dir: Annotated[Path, typer.Argument(help="Design directory to collect.")],
    n_datasets: Annotated[int | None, _N_DATASETS] = None,
    n_seeds: Annotated[int | None, _N_SEEDS] = None,
    n_bins: Annotated[int, typer.Option(min=2)] = 20,
    data_seed: Annotated[int | None, _DATA_SEED] = None,
    init_seed: Annotated[int | None, _INIT_SEED] = None,
) -> None:
    """Decompose a finished design and write its table, npz and figure.

    The grid's shape comes from `design.json`, not these flags: an ambient
    `[uncertainty.collect]` in `deconvolve.toml` re-deriving `n_datasets`/`n_seeds`
    from ordinary config would let `collect` disagree with the grid `freeze`
    actually fixed, silently charging seed variance to the dataset axis (or
    the reverse). A flag typed on this line still wins, exactly as it does
    for `uncertainty run`.
    """
    # Read back out of `settings`, not by name: see the matching note on
    # `uncertainty_run_command`.
    _ = (n_datasets, n_seeds, data_seed, init_seed)

    try:
        frozen: dict[str, Any] = load_frozen(design_dir)
    except FileNotFoundError as error:
        raise typer.BadParameter(str(object=error)) from error
    _require_complete(frozen, design_dir)

    settings: dict[str, Any] = _resolve_cell_settings(ctx, frozen)

    _ = collect(
        design_dir,
        DesignSpec(
            settings["n_datasets"],
            settings["n_seeds"],
            settings["data_seed"],
            settings["init_seed"],
        ),
        n_bins=n_bins,
    )


@app.command(name="leakage-check")
def leakage_check_command(
    poison: Annotated[bool, typer.Option("--poison/--clean", "-X/")] = False,
    sentinel: Annotated[float, typer.Option("--sentinel", "-S")] = float(
        POISON_SENTINEL
    ),
    seed: int = 42,
    init_seed: int = 0,
) -> None:
    run_leakage_check(poison, sentinel, seed, init_seed)


@config_app.command(name="show")
def config_show_command(
    ctx: typer.Context,
    command: Annotated[
        str | None, typer.Argument(help="Limit the listing to one command.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON.")] = False,
) -> None:
    """Show what the config files said, and where each value came from."""

    # The root callback tolerates a `ConfigError` only for this command, and
    # stashes whichever of the two this invocation produced -- never both --
    # on `ctx.meta`, shared by every context in this invocation's chain.
    error: ConfigError | None = ctx.meta.get("deconvolve.config_error")
    if error is not None:
        raise typer.BadParameter(str(object=error)) from error
    resolved: Resolved = ctx.meta["deconvolve.resolved"]
    render(resolved, os.environ, command=command, as_json=as_json)
