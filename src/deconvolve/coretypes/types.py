# Pyrefly checks the array shapes here; ty cannot parse them.
# ty: ignore[invalid-type-form]
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, TypedDict

# `Variables` is used as a runtime annotation by the `@jaxtyped(beartype)`
# functions in `deconvolve.training.steps`, and beartype has to evaluate the
# alias to check it -- so `JaxArray` cannot hide under TYPE_CHECKING.
from jax import Array as JaxArray

if TYPE_CHECKING:
    from os import PathLike
    from typing import Any

    from numpy.typing import ArrayLike, NDArray
    from shape_extensions import IntVar

    from ..training import TrainState
    from .constants import STANDARD_PRECISION

# ---------------------------------
# Plotting
# ---------------------------------


class VarInfo(TypedDict):
    xlim: tuple[float, float]
    xlabel: str
    symbol: str
    mu: float
    sigma: float


# ---------------------------------
# Training
# ---------------------------------
type Variables = list[JaxArray]


class KerasVariable(Protocol):
    @property
    def value(self) -> JaxArray: ...

    def assign(self, value: JaxArray) -> None: ...


class DeconvolveModel(Protocol):
    """Either network: a batch of events in, one number per event out.

    The output keeps its trailing axis of one, so a caller that forgets to
    squeeze it gets an `(n, n)` broadcast, which the shapes here expose.
    """

    @property
    def trainable_variables(self) -> list[KerasVariable]: ...

    @property
    def non_trainable_variables(self) -> list[KerasVariable]: ...

    def __call__(self, inputs: ArrayLike, /) -> JaxArray[[Any, 1]]: ...

    def stateless_call[N: IntVar, D: IntVar](
        self,
        trainable_variables: Variables,
        non_trainable_variables: Variables,
        inputs: JaxArray[[N, D]],
        *,
        training: bool,
    ) -> tuple[JaxArray[[N, 1]], Variables]: ...

    def save(self, filepath: str | PathLike[str]) -> None: ...


class StatelessOptimizer(Protocol):
    @property
    def variables(self) -> list[KerasVariable]: ...

    def build(self, variables: list[KerasVariable], /) -> None: ...

    def stateless_apply(
        self,
        optimizer_variables: Variables,
        grads: Variables,
        trainable_variables: Variables,
    ) -> tuple[Variables, Variables]: ...


# `jax.value_and_grad(..., has_aux=True)` reveals as `(...) -> tuple[Any, Any]`,
# so naming the real shape here is a legal narrowing that types the
# destructuring at the call sites instead of leaving it as `Any`.
#: Both networks' aux carries a second array: the loss each is *scored* on,
#: which is not the loss it is differentiated through once a penalty is on --
#: the dispersion penalty for `g` (see `objectives.weight_dispersion`), the
#: gradient penalty for a Wasserstein critic (`objectives.gradient_penalty`).
type GradsAndAux = tuple[tuple[JaxArray, tuple[Variables, JaxArray]], Variables]
type GenGradsAndAux = GradsAndAux


class DiscGradFn(Protocol):
    def __call__(
        self,
        d_trainable: Variables,
        d_non_trainable: Variables,
        x: JaxArray,
        y: JaxArray,
        w: JaxArray,
        mask: JaxArray,
        /,
    ) -> GradsAndAux: ...


class GenGradFn(Protocol):
    def __call__(
        self,
        g_trainable: Variables,
        g_non_trainable: Variables,
        d_trainable: Variables,
        d_non_trainable: Variables,
        z: JaxArray,
        x: JaxArray,
        y: JaxArray,
        mask: JaxArray,
        /,
    ) -> GenGradsAndAux: ...


class TrainStep(Protocol):
    """A traced ``(state, z, x, y, mask) -> (state, loss)`` update."""

    def __call__[N: IntVar, D: IntVar](
        self,
        state: TrainState,
        z: JaxArray[[N, D]],
        x: JaxArray[[N, D]],
        y: JaxArray[[N]],
        mask: JaxArray[[N]],
        /,
    ) -> tuple[TrainState, JaxArray[[]]]: ...


class EvalStep(Protocol):
    """A traced forward pass with no updates.

    Returns the *unnormalized* masked sums the objective's validation number
    is built from, stacked into one vector, so a scan over batches can
    accumulate them and combine once --- a true mean over the split rather
    than a mean of per-batch means. For BCE that is `(loss total, mask
    total)`; for the critic gap it is the per-class sums `critic_sums` lists.
    """

    def __call__[N: IntVar, D: IntVar](
        self,
        state: TrainState,
        z: JaxArray[[N, D]],
        x: JaxArray[[N, D]],
        y: JaxArray[[N]],
        mask: JaxArray[[N]],
        /,
    ) -> JaxArray: ...


# ---------------------------------
# Baselines
# ---------------------------------


class MetricRecord(TypedDict):
    """JSON schema for one variable at one level in `metrics.json`.

    Fields are Python floats for JSON encoding and decoding. The numerical
    dtypes used to compute the scores belong to `MetricSet`.
    """

    wasserstein_before: float
    wasserstein_after: float
    wasserstein_improvement_pct: float
    jensenshannon_before: float
    jensenshannon_after: float
    jensenshannon_improvement_pct: float
    triangular_before: float
    triangular_after: float
    triangular_improvement_pct: float


class JointMetricRecord(TypedDict):
    """JSON schema for one level of the `joint` object in `metrics.json`.

    The sliced Wasserstein scores and improvement become Python floats
    when the record is built.
    """

    sliced_wasserstein_before: float
    sliced_wasserstein_after: float
    sliced_wasserstein_improvement_pct: float


# ---------------------------------
# Data
# ---------------------------------
type Nested[T] = T | list[Nested[T]]

# Every event array in the pipeline, at the one dtype pinned in
# `deconvolve.coretypes.constants`.
type EventArray = NDArray[STANDARD_PRECISION]
