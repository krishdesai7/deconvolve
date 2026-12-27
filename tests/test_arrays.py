"""Tests for turning a user's arrays into events the package can train on."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from deconvolve.coretypes import STANDARD_PRECISION, Split
from deconvolve.data import coerce_events, split_events, standardize

from tests._api import toy_arrays

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from numpy.typing import NDArray

    type Change = Callable[[dict[str, Any]], dict[str, Any]]


class Frame:
    """What `coerce_events` needs of a DataFrame: `columns` and `__array__`."""

    def __init__(self, values: NDArray[np.double], columns: list[str]) -> None:
        self.values: NDArray[np.double] = values
        self.columns: list[str] = columns

    def __array__(
        self, dtype: np.dtype[Any] | None = None, copy: bool | None = None
    ) -> NDArray[Any]:
        del copy
        return self.values.astype(dtype or self.values.dtype)


_CONVERSIONS: dict[str, Callable[[NDArray[np.double]], object]] = {
    "half": lambda a: a.astype(np.half),
    "integers": lambda a: a.astype(np.intc),
    "lists": lambda a: a.tolist(),
    "fortran": np.asfortranarray,
}


@pytest.mark.parametrize("convert", _CONVERSIONS.values(), ids=_CONVERSIONS)
def test_any_real_input_becomes_the_package_precision(
    convert: Callable[[NDArray[np.double]], object],
) -> None:
    arrays = toy_arrays()
    raw, names = coerce_events(
        convert(arrays["z_gen"]),
        convert(arrays["x_sim"]),
        convert(arrays["x_data"]),
        convert(arrays["z_truth"]),
    )
    assert raw.z_truth is not None
    for array in (raw.z_gen, raw.x_sim, raw.x_data, raw.z_truth):
        assert array.dtype == STANDARD_PRECISION
        assert array.flags.c_contiguous
    assert names == ("dim_0", "dim_1")


def test_one_dimensional_input_is_one_feature() -> None:
    raw, names = coerce_events(np.arange(9.0), np.arange(9.0), np.arange(5.0))
    assert raw.z_gen.shape == (9, 1)
    assert raw.x_data.shape == (5, 1)
    assert names == ("dim_0",)
    assert raw.z_truth is None


def test_later_edits_do_not_reach_the_events() -> None:
    arrays = toy_arrays()
    z_gen = arrays["z_gen"].astype(STANDARD_PRECISION)
    raw, _ = coerce_events(z_gen, arrays["x_sim"], arrays["x_data"])
    before = raw.z_gen.copy()
    z_gen[:] = 0
    np.testing.assert_array_equal(raw.z_gen, before)


def test_a_dataframe_names_the_observables() -> None:
    arrays = toy_arrays()
    named: dict[str, Any] = {**arrays, "z_gen": Frame(arrays["z_gen"], ["m", "w"])}
    assert coerce_events(**named)[1] == ("m", "w")
    assert coerce_events(**named, variables=["a", "b"])[1] == ("a", "b")


def test_dataframes_that_disagree_on_the_order_are_refused() -> None:
    arrays = toy_arrays()
    named: dict[str, Any] = {
        **arrays,
        "z_gen": Frame(arrays["z_gen"], ["m", "w"]),
        "x_sim": Frame(arrays["x_sim"], ["w", "m"]),
    }
    with pytest.raises(ValueError, match=r"x_sim.*order"):
        _ = coerce_events(**named)


_DISAGREEING: dict[str, dict[str, list[str]]] = {
    "z_gen has no names": {"x_sim": ["m", "w"], "x_data": ["w", "m"]},
    "z_gen has its own": {
        "z_gen": ["gen_m", "gen_w"],
        "x_sim": ["m", "w"],
        "x_data": ["w", "m"],
    },
}


@pytest.mark.parametrize("columns", _DISAGREEING.values(), ids=_DISAGREEING)
def test_every_pair_of_dataframes_must_agree(columns: dict[str, list[str]]) -> None:
    arrays = toy_arrays()
    named: dict[str, Any] = {
        name: Frame(arrays[name], names) for name, names in columns.items()
    }
    with pytest.raises(ValueError, match=r"x_data.*x_sim.*order"):
        _ = coerce_events(**{**arrays, **named})


def test_variables_cannot_reorder_a_dataframe() -> None:
    arrays = toy_arrays()
    named: dict[str, Any] = {**arrays, "z_gen": Frame(arrays["z_gen"], ["m", "w"])}
    with pytest.raises(ValueError, match=r"z_gen.*variables.*order"):
        _ = coerce_events(**named, variables=["w", "m"])


def test_names_become_plain_strings() -> None:
    names: Any = np.array(["m", "w"])
    _, resolved = coerce_events(**toy_arrays(), variables=names)
    assert [type(name) for name in resolved] == [str, str]


@pytest.mark.parametrize("unit", [1e-25, 1e-18, 1e18, 1e25])
def test_any_unit_can_be_standardized(unit: float) -> None:
    # Squared, these overflow or underflow the package's precision.
    arrays = toy_arrays()
    expected, _ = standardize(coerce_events(**arrays)[0])
    scaled, scale = standardize(
        coerce_events(**{name: a * unit for name, a in arrays.items()})[0]
    )
    for before, after in zip(expected, scaled, strict=True):
        assert before is not None
        assert after is not None
        np.testing.assert_allclose(after, before, atol=1e-3)
    assert {type(value) for column in scale for value in column} == {STANDARD_PRECISION}


def test_dataframes_may_name_their_levels_differently() -> None:
    arrays = toy_arrays()
    named: dict[str, Any] = {
        **arrays,
        "z_gen": Frame(arrays["z_gen"], ["gen_m", "gen_w"]),
        "x_sim": Frame(arrays["x_sim"], ["sim_m", "sim_w"]),
    }
    assert coerce_events(**named)[1] == ("gen_m", "gen_w")


def _with_nan(arrays: dict[str, Any]) -> dict[str, Any]:
    x_data = arrays["x_data"].copy()
    x_data[:4] = np.nan
    x_data[4, 1] = np.inf
    return {"x_data": x_data}


def _overflowing(arrays: dict[str, Any]) -> dict[str, Any]:
    z_gen = arrays["z_gen"].copy()
    z_gen[3, 0] = 1e300
    return {"z_gen": z_gen}


def _constant(arrays: dict[str, Any]) -> dict[str, Any]:
    z_gen = arrays["z_gen"].copy()
    z_gen[:, 1] = 0.1
    return {"z_gen": z_gen}


def _constant_once_narrowed(arrays: dict[str, Any]) -> dict[str, Any]:
    z_gen = arrays["z_gen"].copy()
    z_gen[:, 1] = 1e9 + (z_gen[:, 1] - 50.0)
    return {"z_gen": z_gen}


def _coarse_once_narrowed(name: str, /) -> Change:
    """Near 1.7e9 the package's precision moves in steps of 128."""

    def change(arrays: dict[str, Any]) -> dict[str, Any]:
        changed = {key: a * 100.0 for key, a in arrays.items()}
        changed[name] = changed[name] + 1.7e9
        return changed

    return change


_BAD_INPUT: list[tuple[Change, str]] = [
    (lambda a: {"x_sim": a["x_sim"][:-1]}, r"z_gen has 900 rows.*x_sim has 899"),
    (lambda a: {"z_truth": a["z_truth"][:-1]}, r"600 rows.*z_truth has 599"),
    (
        lambda _: {"x_data": np.ones(shape=(600, 3))},
        r"x_data has 3 features.*z_gen has 2",
    ),
    (_with_nan, r"x_data.*5 rows"),
    (_overflowing, r"z_gen.*1 row"),
    (_constant, r"dim_1.*constant"),
    (_constant_once_narrowed, r"dim_1.*constant"),
    (_coarse_once_narrowed("z_gen"), r"z_gen.*dim_0.*steps of 128.*offset"),
    (_coarse_once_narrowed("x_data"), r"x_data.*dim_0.*steps of 128.*offset"),
    (lambda _: {"variables": ["a"]}, r"1 name.*2 features"),
    (lambda _: {"variables": ["a", "a"]}, r"duplicate"),
    (lambda _: {"variables": "ab"}, r"variables.*list"),
    (lambda a: {"z_gen": np.ma.masked_less(a["z_gen"], 50)}, r"z_gen.*masked"),
    (lambda _: {"variables": [1, 2]}, r"variables.*1.*string"),
    (lambda _: {"variables": {"a", "b"}}, r"variables.*order"),
    (
        lambda a: {"z_gen": list(np.ma.masked_less(a["z_gen"], 50))},
        r"z_gen.*masked",
    ),
    (lambda a: {"x_sim": a["x_sim"] + 1j}, r"x_sim.*real numbers"),
    (lambda a: {"x_sim": a["x_sim"].astype(str)}, r"x_sim.*real numbers"),
    (lambda a: {"x_sim": a["x_sim"].astype(object)}, r"x_sim.*real numbers"),
    (lambda a: {"z_gen": a["z_gen"][None]}, r"z_gen.*3 dimensions"),
    (lambda a: {"x_data": a["x_data"][:0], "z_truth": None}, r"x_data.*no events"),
]


@pytest.mark.parametrize(("change", "match"), _BAD_INPUT)
def test_bad_input_is_named(change: Change, match: str) -> None:
    arrays = toy_arrays()
    changed: dict[str, Any] = {**arrays, **change(arrays)}
    with pytest.raises(ValueError, match=match):
        _ = coerce_events(**changed)


def test_one_far_outlier_does_not_make_a_column_coarse() -> None:
    arrays = toy_arrays()
    arrays["x_data"][0] = 1e9
    raw, _ = coerce_events(**arrays)
    assert raw.x_data.max() == pytest.approx(1e9)


def test_every_level_is_scaled_by_z_gen() -> None:
    raw, _ = coerce_events(**toy_arrays())
    scaled, scale = standardize(raw)
    np.testing.assert_allclose(scaled.z_gen.mean(axis=0), 0.0, atol=1e-4)
    np.testing.assert_allclose(scaled.z_gen.std(axis=0), 1.0, rtol=1e-4)
    for before, after in zip(raw, scaled, strict=True):
        assert before is not None
        assert after is not None
        for i, (mu, sigma) in enumerate(scale):
            np.testing.assert_allclose(after[:, i] * sigma + mu, before[:, i], 1e-5)


def test_events_without_truth_split_without_truth() -> None:
    arrays = toy_arrays()
    raw, _ = coerce_events(arrays["z_gen"], arrays["x_sim"], arrays["x_data"])
    scaled, _ = standardize(raw)
    assert scaled.z_truth is None
    splits = split_events(scaled, batch_size=64, seed=1)
    everything = splits.select(Split.ALL).partition()
    assert not everything.has_truth
    assert len(everything.mc) == 900
    assert len(everything.data) == 600
