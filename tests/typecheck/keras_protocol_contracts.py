# Pyrefly checks the array shapes here; ty cannot parse them.
# ty: ignore[invalid-type-form, not-subscriptable]
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, assert_type

from deconvolve.coretypes import (
    DeconvolveModel,
    KerasVariable,
    Variables,
)
from deconvolve.evaluation.evaluate import _get_weights as evaluate_weights

# Specifically what this test is checking
from deconvolve.evaluation.plotting import _get_weights as plotting_weights  # pyrefly: ignore[implicit-reexport]
from deconvolve.training.models import (
    backend,
    build_discriminator,
    build_generator,
    epsilon,
    load_model,
    set_random_seed,
)
from deconvolve.training.steps import make_steps
from deconvolve.workflows.train import _load_artifacts
from jax._src.basearray import Array as JaxArray

if TYPE_CHECKING:
    from deconvolve.coretypes import EvalStep, EventArray, StatelessOptimizer, TrainStep
    from deconvolve.training.state import TrainResult
    from numpy.typing import ArrayLike
    from shape_extensions import IntVar


def check_protocol_surfaces[N: IntVar, D: IntVar](
    model: DeconvolveModel,
    optimizer: StatelessOptimizer,
    variable: KerasVariable,
    inputs: ArrayLike,
    batch: JaxArray[[N, D]],
    state: Variables,
) -> None:
    assert_type(model.trainable_variables, list[KerasVariable])
    assert_type(model.non_trainable_variables, list[KerasVariable])
    assert_type(model(inputs), JaxArray[[Any, 1]])
    output, next_state = model.stateless_call(state, state, batch, training=True)
    assert_type(output, JaxArray[[N, 1]])
    assert_type(next_state, Variables)
    model.save(filepath="model.keras")

    assert_type(variable.value, JaxArray)
    variable.assign(value=state[0])

    optimizer.build(model.trainable_variables)
    assert_type(optimizer.variables, list[KerasVariable])
    trainable, optimizer_state = optimizer.stateless_apply(state, state, state)
    assert_type(trainable, Variables)
    assert_type(optimizer_state, Variables)


def check_training_boundary(
    model: DeconvolveModel, optimizer: StatelessOptimizer
) -> None:
    assert_type(build_generator(), DeconvolveModel)
    assert_type(build_discriminator(), DeconvolveModel)
    assert_type(load_model(Path("generator.keras")), DeconvolveModel)
    assert_type(backend(), str)
    assert_type(epsilon(), float)
    assert_type(set_random_seed(0), None)
    _: tuple[TrainStep, TrainStep, EvalStep] = make_steps(
        g=model, d=model, opt_g=optimizer, opt_d=optimizer, lambda_dispersion=0.0
    )


def check_model_consumers(
    model: DeconvolveModel,
    inputs: EventArray,
    result: TrainResult,
) -> None:
    _ = evaluate_weights(g=model, z_gen=inputs)
    _ = plotting_weights(g=model, z_gen=inputs)
    assert_type(result.g, DeconvolveModel)
    loaded, _ = _load_artifacts(run_dir=Path("run"))
    assert_type(loaded, DeconvolveModel)
