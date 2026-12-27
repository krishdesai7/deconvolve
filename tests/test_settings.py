"""`Config` scopes, and what an API call may touch while it runs."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pytest
from deconvolve.instrumentation import Config, settings, timing
from deconvolve.instrumentation.settings import Settings, current, session

if TYPE_CHECKING:
    from collections.abc import Iterator

LOGGER = logging.getLogger("deconvolve")


@pytest.fixture(autouse=True)
def _restore_settings() -> Iterator[None]:
    before = settings.replace_current(Settings())
    yield
    _ = settings.replace_current(before)


class TestConfig:
    def test_set_lasts(self) -> None:
        Config.set(progress=False)
        Config.set(log_level="info")
        assert current() == Settings(progress=False, log_level="info")

    def test_nested_scopes_restore_what_they_found(self) -> None:
        with Config(progress=False):
            with Config(latex=False):
                assert current() == Settings(progress=False, latex=False)
            assert current() == Settings(progress=False)
        assert current() == Settings()

    def test_it_restores_after_an_exception(self) -> None:
        with pytest.raises(ZeroDivisionError), Config(progress=False):
            raise ZeroDivisionError
        assert current() == Settings()

    def test_making_one_changes_nothing(self) -> None:
        scope = Config(progress=False)

        @scope
        def inside() -> Settings:
            return current()

        assert current() == Settings()
        assert inside() == Settings(progress=False)
        assert current() == Settings()

    def test_a_recursive_function_restores(self) -> None:
        @Config(progress=False)
        def countdown(n: int) -> None:
            if n:
                countdown(n - 1)
            assert current() == Settings(progress=False)

        countdown(2)
        assert current() == Settings()

    @pytest.mark.parametrize(
        ("options", "error"),
        [
            ({"colour": "red"}, TypeError),
            ({"log_level": "loud"}, ValueError),
            ({"log_level": 15}, ValueError),
            ({"log_level": 1.5}, ValueError),
            ({"latex": "maybe"}, ValueError),
        ],
        ids=str,
    )
    def test_a_bad_option_is_refused(
        self, options: dict[str, Any], error: type[Exception]
    ) -> None:
        with pytest.raises(error, match=next(iter(options))):
            _ = Config(**options)
        with pytest.raises(error, match=next(iter(options))):
            Config.set(**options)
        assert current() == Settings()


class TestSession:
    def test_it_puts_the_logger_back(self) -> None:
        root = (logging.root.level, list(logging.root.handlers))
        before = (LOGGER.level, list(LOGGER.handlers))
        with Config(log_level="debug"), session():
            assert LOGGER.level == logging.DEBUG
            assert (logging.root.level, list(logging.root.handlers)) == root
        assert (LOGGER.level, list(LOGGER.handlers)) == before

    def test_a_message_is_shown_once_with_no_logging_set_up(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(logging.root, "handlers", [])
        monkeypatch.setattr(LOGGER, "handlers", [])
        with Config(log_level="info"), session(), session():
            LOGGER.info("hello")
            LOGGER.debug("quiet")
        assert capsys.readouterr().err == "hello\n"

    def test_it_records_only_if_asked(self) -> None:
        with session() as recorder, timing.phase("train"):
            pass
        assert recorder is not None
        assert [p.name for p in recorder.records] == ["train"]
        with Config(timing=False), session() as nothing:
            assert nothing is None


def test_isolated_phases_stay_apart() -> None:
    timing.enable(True)
    try:
        with timing.phase("outer"):
            with timing.isolated(True) as recorder, timing.phase("inner"):
                pass
            with timing.isolated(False):
                assert not timing.is_enabled()
            with pytest.raises(ZeroDivisionError), timing.isolated(False):
                raise ZeroDivisionError
        assert [p.name for p in timing.phases()] == ["outer"]
        assert recorder is not None
        assert [(p.name, p.depth) for p in recorder.records] == [("inner", 0)]

        with timing.isolated(True, recorder), timing.phase("later"):
            pass
        assert [p.name for p in recorder.records] == ["inner", "later"]
    finally:
        timing.enable(False)


def test_the_logging_modules_own_levels_are_accepted() -> None:
    with Config(log_level=logging.INFO):
        assert current().log_level == "info"
