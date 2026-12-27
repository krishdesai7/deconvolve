# Pyrefly checks the array shapes here; ty cannot parse them.
# ty: ignore[invalid-type-form]
"""Adversarial training loop for Deconvolve, as a single fused XLA program.

Keras 3 with the JAX backend. The min-max game needs two optimizers driven at
different cadences against a shared loss, which does not fit `Model.fit`, so
this module implements a hand-rolled loop. It follows the standard Keras 3 +
JAX pattern: model state lives in JAX pytrees (`TrainState`) for the duration
of training, updates go through `stateless_call`/`stateless_apply`, and each
step is a single jitted function (`steps`). Values are written back into the Keras
models at the end so the returned objects are ordinary, saveable
`keras.Model`s.

The training loop is not a Python loop over batches: the dataset is moved to
device once (`deconvolve.data.device`), one epoch is a `lax.scan` over grouped
batch indices, and the epoch loop is a `lax.scan` with a fixed trip count, so a
whole run compiles to one program and the batch gathers fuse into the first
`Dense`. Every epoch's parameters are retained so a checkpoint can be selected
on the host once the scan is done, by detector-level MMD against a validation
subsample (`selection`).

The loss math is plain `jnp` (`objectives`). `stateless_call`/`stateless_apply`
are the only Keras calls inside the trace. `lax.scan` and `jax.random` are both
native JAX.

`train(fused=False)` runs the very same epoch function from an ordinary Python
`for`. It is still one XLA program per epoch, but it keeps breakpoints,
readable tracebacks and host-side logging, which can be helpful for debugging
when a run goes wrong.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import keras
import numpy as np
from jax import lax
from jaxtyping import Array, Float, Int
from shape_extensions import static_jaxtyping

from ..coretypes import (
    COMPILE_CACHE_DIR,
    DEFAULT_LAMBDA_DISPERSION,
    LAMBDA_GP,
    Objective,
)
from ..data import DeviceSplits, EvalSplit, gather, train_indices
from ..instrumentation import is_enabled, phase
from .models import backend, build_discriminator, build_generator, set_random_seed
from .objectives import OBJECTIVE_FNS
from .selection import select_by_mmd
from .state import EpochParams, RunCarry, TrainResult, initial_state
from .steps import make_steps

if TYPE_CHECKING:
    from collections.abc import Callable
    from logging import Logger
    from typing import Any, Final

    from jax.stages import Compiled
    from jaxtyping import PRNGKeyArray
    from numpy.typing import NDArray
    from shape_extensions import IntVar

    from ..coretypes import (
        DatasetSplits,
        DeconvolveModel,
        EvalStep,
        EventArray,
        StatelessOptimizer,
        TrainStep,
    )
    from ..data import TrainSplit
    from .objectives import ObjectiveFns
    from .selection import Selection
    from .state import TrainState


logger: Logger = logging.getLogger(name=__name__)

if backend() != "jax":
    # Importing `keras` before `deconvolve` wins the race for the backend, and the
    # jitted steps below fail deep inside a trace.
    raise RuntimeError(
        "deconvolve.training.engine requires the JAX backend, got "
        f"{backend()!r}. "
        "Import `deconvolve` (or any deconvolve.* module) before `keras`, or set "
        "KERAS_BACKEND=jax in the environment."
    )

_HISTORY_KEYS: Final[tuple[str, str, str]] = ("train_d", "train_g", "val_d")
"""The per-epoch history columns the scan records.

Every column is `d`'s unpenalised loss on the same scale -- the weighted BCE,
or under `Objective.wasserstein` the negated critic gap (`_make_pass` negates
`g_loss` back before recording it, so `train_g` is that loss at the
generator's batch rather than the objective g descends). Validation measures
it in exactly one place: `eval_step` runs once per epoch and both networks are
scored by that number.
"""

_MIN_PER_CLASS: Final[int] = 2
"""The fewest events of each class a split can hold.

The unbiased MMD divides by `n * (n - 1)`. With a single nature event it is NaN,
and `argmin` over NaN silently restores the first epoch.
"""

_SCARCE_PER_BATCH: Final[int] = 5
"""Below this many events of a class per batch, on average, `train` warns.

A batch with none of a class has nothing to balance the other class against. At
a mean of 5 that is under 1% of batches, and it grows quickly below.
"""


# Pyrefly's own shape syntax: it drops jaxtyping shapes inside a module-level
# alias, silently. `type` never evaluates these, so nothing sees them at runtime.
type OnePass = Callable[
    [TrainState, PRNGKeyArray], tuple[TrainState, Array[[]], Array[[]]]
]
"""One epoch of updates: `(state, key) -> (state, train_d, train_g)`."""

type Evaluate = Callable[[TrainState, EvalSplit[Any, Any, Any]], Array[[]]]
"""`d`'s unpenalised loss over a whole split."""

type EpochOutputs = tuple[Array[[3]], EpochParams]
"""What one epoch emits: its `_HISTORY_KEYS` row and its parameters."""

type EpochFn = Callable[[RunCarry, Array[[]]], tuple[RunCarry, EpochOutputs]]
"""The scan body over epochs."""


def _make_pass[N: IntVar, D: IntVar](
    train: TrainSplit[N, D],
    disc_step: TrainStep,
    gen_step: TrainStep,
    *,
    batch_size: int,
    n_disc_steps: int,
) -> OnePass:
    """Build the scanned pass over one epoch's grouped batch indices.

    `d` updates every batch and `g` once per group of `n_disc_steps`, the usual
    adversarial cadence, giving the discriminator a head start each round. The
    generator loss is negated back to d's sign convention so the two curves
    stay directly comparable in the history.
    """

    @static_jaxtyping("b")
    def _disc_body(
        state: TrainState, idx: Int[Array, " b"]
    ) -> tuple[TrainState, Float[Array, ""]]:
        z, x, y = gather(train, idx)
        return disc_step(state, z, x, y, jnp.ones_like(a=y))

    @static_jaxtyping("s b")
    def _group(
        state: TrainState, group_idx: Int[Array, "s b"]
    ) -> tuple[TrainState, tuple[Float[Array, " s"], Float[Array, ""]]]:
        state, d_losses = lax.scan(f=_disc_body, init=state, xs=group_idx)
        # The generator updates once per group, on the group's first batch.
        z, x, y = gather(train, group_idx[0])
        state, g_loss = gen_step(state, z, x, y, jnp.ones_like(a=y))
        return state, (d_losses, -g_loss)

    @static_jaxtyping("groups disc batch")
    def one_pass(
        state: TrainState, key: PRNGKeyArray
    ) -> tuple[TrainState, Float[Array, ""], Float[Array, ""]]:
        idx: Int[Array, "groups disc batch"] = train_indices(
            key, train.n, batch_size, n_disc_steps
        )
        state, (d_losses, g_losses) = lax.scan(f=_group, init=state, xs=idx)
        return (
            state,
            jnp.sum(a=d_losses) / d_losses.size,
            jnp.sum(a=g_losses) / g_losses.size,
        )

    return one_pass


def _make_eval(eval_step: EvalStep, objective: Objective) -> Evaluate:
    """Build the scanned forward pass over a pre-batched, masked split.

    The scan adds up the sums `eval_step` hands back, and `objective` combines
    them into the one validation number once the split is done.
    """

    fns: ObjectiveFns = OBJECTIVE_FNS[objective]

    @static_jaxtyping("k")
    def evaluate[NB: IntVar, B: IntVar, D: IntVar](
        state: TrainState, split: EvalSplit[NB, B, D]
    ) -> Float[Array, ""]:
        @static_jaxtyping("b d")
        def _body(
            acc: Float[Array, " k"],
            batch: tuple[
                Float[Array, "b d"],
                Float[Array, "b d"],
                Float[Array, " b"],
                Float[Array, " b"],
            ],
        ) -> tuple[Float[Array, " k"], None]:
            z, x, y, mask = batch
            return acc + eval_step(state, z, x, y, mask), None

        zero: Float[Array, " k"] = jnp.zeros(shape=(fns.n_sums,), dtype=split.z.dtype)
        sums, _ = lax.scan(
            f=_body, init=zero, xs=(split.z, split.x, split.y, split.mask)
        )
        return fns.from_sums(sums)

    return evaluate


@static_jaxtyping("")
def _make_epoch[D: IntVar](
    data: DeviceSplits[D],
    one_pass: OnePass,
    evaluate: Evaluate,
    *,
    n_epochs: int,
    log_every: int,
    on_epoch: Callable[[int], None] | None = None,
) -> EpochFn:
    """Build the pure ``(RunCarry, epoch) -> (RunCarry, outputs)`` scan body.

    Nothing about model quality is decided here. The loop trains, records, and
    emits; selection is a host-side read of what it emitted, keeping `z_true`
    out of the traced program entirely.
    """

    def _log(
        epoch: Int[Array, ""],
        train_d: Float[Array, ""],
        train_g: Float[Array, ""],
        val_d: Float[Array, ""],
    ) -> None:
        logger.info(
            "Epoch %3d/%d  D: %.4f  G: %.4f  | Val: %.4f",
            int(epoch) + 1,
            n_epochs,
            float(train_d),
            float(train_g),
            float(val_d),
        )

    def _report(epoch: Int[Array, ""]) -> None:
        if on_epoch is not None:
            on_epoch(int(epoch) + 1)

    def epoch(
        carry: RunCarry, epoch_idx: Int[Array, ""]
    ) -> tuple[RunCarry, EpochOutputs]:
        key, subkey = jax.random.split(carry.key)
        state, train_d, train_g = one_pass(carry.state, subkey)
        val_d: Float[Array, ""] = evaluate(state, data.val)
        lax.cond(
            pred=(epoch_idx % log_every) == 0,
            true_fun=lambda: jax.debug.callback(
                _log, epoch_idx, train_d, train_g, val_d, ordered=True
            ),
            false_fun=lambda: None,
        )
        if on_epoch is not None:
            jax.debug.callback(_report, epoch_idx, ordered=True)
        row: Float[Array, " 3"] = jnp.stack(arrays=[train_d, train_g, val_d])
        params = EpochParams(
            g_trainable=state.g_trainable,
            g_non_trainable=state.g_non_trainable,
            d_trainable=state.d_trainable,
            d_non_trainable=state.d_non_trainable,
        )
        return RunCarry(state=state, key=key), (row, params)

    return epoch


@static_jaxtyping("epochs")
def _run(
    carry: RunCarry,
    epoch: EpochFn,
    *,
    n_epochs: int,
    fused: bool,
) -> tuple[RunCarry, Float[Array, "epochs 3"], EpochParams]:
    """Drive the epoch loop, either inside XLA or from Python."""
    steps: Int[Array, " epochs"] = jnp.arange(start=n_epochs, dtype=jnp.int32)
    if fused:

        def scan_epochs(
            c: RunCarry, xs: Array
        ) -> tuple[RunCarry, tuple[Array, EpochParams]]:
            return lax.scan(epoch, c, xs)

        run = jax.jit(scan_epochs)
        if is_enabled():
            # Ahead-of-time, so the timer can see where compile ends and
            # execution begins. `lower().compile()` then calling the compiled
            # object does the same work `run(carry, steps)` does internally,
            # persistent cache included, split at a boundary an ordinary call
            # does not expose. Gated, so the default path stays the single
            # call `TestFusion` pins.
            with phase("compile") as timer:
                compiled: Compiled = timer.block(run.lower(carry, steps).compile())
            with phase("epochs") as timer:
                carry, (rows, params) = timer.block(
                    cast(
                        typ="tuple[RunCarry, tuple[Array, EpochParams]]",
                        val=compiled(carry, steps),
                    )
                )
            return carry, rows, params
        carry, (rows, params) = run(carry, steps)
        return carry, rows, params
    step = jax.jit(epoch)
    rows_out: list[Array] = []
    params_out: list[EpochParams] = []
    for i in range(n_epochs):
        carry, (row, params) = step(carry, steps[i])
        rows_out.append(row)
        params_out.append(params)

    def stack(*leaves: Array) -> Array:
        return jnp.stack(arrays=leaves)

    stacked: EpochParams = cast(
        typ="EpochParams",
        val=jax.tree.map(stack, *params_out),
    )
    return carry, jnp.stack(arrays=rows_out), stacked


def _use_compilation_cache() -> None:
    """Point XLA's persistent cache at `COMPILE_CACHE_DIR`.

    Compilation is the largest single time cost in a short run:
    `benchmarks/boundary.py` on an A100 measures 4.60s of compile time against
    0.034s per epoch, so a 100-epoch run spends half its wall clock in XLA. The
    cache keys on lowered HLO rather than on Python identity, so a freshly
    built `jax.jit` still hits it. It lives on disk, so an ensemble of N
    interpreters compiling the same architecture pays the cost once instead of
    N times.

    It sets `min_compile_time_secs` to zero rather than leaving JAX's default
    of 1.0s, which would leave Deconvolve's cache entirely empty: the run compiles a
    few dozen executables that total 4.6s and no single one of them clears a
    second.

    Whatever the caller configured wins, so `JAX_COMPILATION_CACHE_DIR`,
    `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS`, or a `jax.config.update`
    before `train` still overrides this, and an unwritable directory costs a
    warning from JAX rather than the run.

    The path is resolved before it is handed over: JAX opens the cache once
    and keeps the string, so the default's leading `.` would follow any later
    `chdir` and turn every write into a `FileNotFoundError` -- which JAX also
    reports as a warning rather than an error, so the run would go on quietly
    recompiling. Resolving pins it to the directory the datasets came from.
    """
    if jax.config.jax_compilation_cache_dir is not None:
        return
    jax.config.update(
        name="jax_compilation_cache_dir", val=str(object=COMPILE_CACHE_DIR.resolve())
    )
    if "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in os.environ:
        jax.config.update(name="jax_persistent_cache_min_compile_time_secs", val=0.0)
    logger.debug("XLA compilation cache: %s", COMPILE_CACHE_DIR.resolve())


def _check_class_counts(splits: DatasetSplits, /) -> None:
    """Refuse a sample with too little of either class, and warn if it is scarce.

    Read off the labels alone, and before anything is built, so a run that could
    only end in a meaningless checkpoint does not spend its training time first.
    """
    counts: dict[str, tuple[int, int]] = {}
    for name, split in (
        ("train", splits.train),
        ("val", splits.val),
        ("test", splits.test),
    ):
        y: NDArray[np.ubyte] = split.data.y
        n_nature = int(np.count_nonzero(a=y))
        counts[name] = (n_nature, len(y) - n_nature)
    if min(min(pair) for pair in counts.values()) < _MIN_PER_CLASS:
        found: str = "; ".join(
            f"{name}: {nature} nature, {mc} MC" for name, (nature, mc) in counts.items()
        )
        raise ValueError(
            f"every split needs at least {_MIN_PER_CLASS} nature and "
            f"{_MIN_PER_CLASS} MC events, but this sample has {found}. "
            "It needs more events of whichever is short."
        )
    batch_size: int = splits.train.batch_size
    for label, count in zip(("nature", "MC"), counts["train"], strict=True):
        expected: float = batch_size * count / splits.train.size
        if expected < _SCARCE_PER_BATCH:
            logger.warning(
                "a batch of %d holds about %.1f %s events on average; some batches "
                "will have none, and the loss is then not balanced between the "
                "classes",
                batch_size,
                expected,
                label,
            )


@static_jaxtyping("epochs")
def _unpack_history(history: Float[Array, "epochs 3"]) -> dict[str, list[float]]:
    rows: EventArray = np.asarray(a=history)
    return {key: rows[:, i].tolist() for i, key in enumerate(iterable=_HISTORY_KEYS)}


def train(
    splits: DatasetSplits,
    dim: int,
    hidden_units: int,
    n_layers: int,
    seed: int | None,
    n_epochs: int = 100,
    n_disc_steps: int = 5,
    lr_g: float = 3e-5,
    lr_d: float = 1e-4,
    lambda_dispersion: float | None = None,
    log_every: int = 1,
    *,
    objective: Objective = Objective.bce,
    fused: bool = True,
    on_epoch: Callable[[int], None] | None = None,
) -> TrainResult:
    """Train the generator and discriminator, then select a checkpoint.

    `seed` seeds weight initialization *only*. The train/val/test split and
    the per-epoch batch order come from the dataset's own seed
    (`DeconvolveDataset`), which draws from an independent generator. Varying
    `seed` across runs therefore estimates training/initialization variance at
    fixed data, i.e., the usual HEP model-uncertainty ensemble, while varying
    the dataset seed instead would fold in split variance.

    The networks are Dense-only with no dropout or batch norm and Adam is
    deterministic, so the two seeds together fully determine a run (up to
    non-deterministic GPU reductions).

    There is no `patience` or `min_delta`: `n_epochs` is a fixed `lax.scan`
    trip count, and every epoch's parameters are retained so selection can
    happen once the scan is done, reading a detector-level MMD curve rather
    than tracking a running best inside the trace.

    Args:
        seed: The weight-initialization seed. `None` draws one from system
            entropy. Either way the value used is returned, so a run stays
            reproducible after the fact without having to decide up front that
            it is worth reproducing.
        n_disc_steps: Discriminator steps per generator step.
        lambda_dispersion: The penalty on the variance of `g`'s weights. `None`
            takes the objective's tuned value (`DEFAULT_LAMBDA_DISPERSION`),
            since the two objectives need values ~30x apart.
        objective: The divergence the game minimizes (see `Objective`). The
            Wasserstein critic gets a linear head and a gradient penalty, and
            both optimizers drop Adam's momentum (beta_1=0, beta_2=0.9), the
            WGAN-GP setting.
        fused: Whether to run the whole epoch loop as one `lax.scan` (the
            default) or drive the identical per-epoch function from a Python
            `for` for debugging. The two must train identically and select the
            same epoch; only the recorded `val_d` may differ, by float32
            rounding, since XLA can order that reduction differently.
        on_epoch: Called from inside the running program with the number of
            epochs done so far, for a progress display.
    """
    _check_class_counts(splits)
    _use_compilation_cache()

    if lambda_dispersion is None:
        lambda_dispersion = DEFAULT_LAMBDA_DISPERSION[objective]

    if seed is None:
        # No-argument SeedSequence always fills `entropy` with int drawn from OS.
        seed = cast(typ=int, val=np.random.SeedSequence().entropy) % 2**31
    set_random_seed(seed)

    batch_size: int = splits.train.batch_size
    with phase("transfer") as timer:
        # The single host->device transfer of a run. Blocked inside the clock,
        # or an async copy is charged to whatever runs next.
        data = timer.block(DeviceSplits.from_splits(splits))

    g: DeconvolveModel = build_generator(dim, hidden_units, n_layers)
    wasserstein: bool = objective == Objective.wasserstein
    d: DeconvolveModel = build_discriminator(
        dim, hidden_units, n_layers, critic=wasserstein
    )
    # Momentum chases a critic whose target moves every step; WGAN-GP drops it.
    betas: dict[str, float] = {"beta_1": 0.0, "beta_2": 0.9} if wasserstein else {}
    opt_g: StatelessOptimizer = keras.optimizers.Adam(learning_rate=lr_g, **betas)
    opt_d: StatelessOptimizer = keras.optimizers.Adam(learning_rate=lr_d, **betas)
    opt_g.build(g.trainable_variables)
    opt_d.build(d.trainable_variables)

    state: TrainState = initial_state(g, d, opt_g, opt_d)
    disc_step, gen_step, eval_step = make_steps(
        g, d, opt_g, opt_d, lambda_dispersion, objective=objective, lambda_gp=LAMBDA_GP
    )
    one_pass: OnePass = _make_pass(
        data.train,
        disc_step,
        gen_step,
        batch_size=batch_size,
        n_disc_steps=n_disc_steps,
    )
    evaluate: Evaluate = _make_eval(eval_step, objective)
    epoch: EpochFn = _make_epoch(
        data,
        one_pass,
        evaluate,
        n_epochs=n_epochs,
        log_every=log_every,
        on_epoch=on_epoch,
    )

    # Batch order follows `data_seed`, not the init seed: an ensemble loop over
    # `--seed` must see identical data on every arm.
    carry = RunCarry(state=state, key=jax.random.key(data.data_seed))

    _final, rows, params = _run(carry, epoch, n_epochs=n_epochs, fused=fused)
    history: dict[str, list[float]] = _unpack_history(history=rows)

    with phase("select"):
        selected: Selection = select_by_mmd(g, d, splits, params)

    logger.info("Init seed %d", seed)
    return TrainResult(
        g,
        d,
        history=history | selected.curves,
        seed=seed,
        best_epoch=selected.best_epoch,
        params=params,
        mmd_test=selected.mmd_test,
        sigmas=selected.sigmas,
    )
