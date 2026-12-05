"""Тесты настройки логирования."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from agentic_design_group.logging_setup import LOG_FORMAT, configure_logging


@contextmanager
def clean_root() -> Iterator[logging.Logger]:
    """Корневой логгер без обработчиков; исходное состояние восстанавливается.

    Очистка делается внутри теста: pytest добавляет свои обработчики
    на каждую фазу, поэтому фикстура здесь не подходит.
    """
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    root.handlers.clear()
    try:
        yield root
    finally:
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)


def test_configure_logging_adds_handler_with_format() -> None:
    with clean_root() as root:
        configure_logging()

        assert len(root.handlers) == 1
        formatter = root.handlers[0].formatter
        assert formatter is not None
        assert formatter._fmt == LOG_FORMAT
        assert root.level == logging.INFO


def test_configure_logging_idempotent() -> None:
    """Повторный вызов не дублирует обработчики."""
    with clean_root() as root:
        configure_logging()
        count = len(root.handlers)
        configure_logging("DEBUG")
        assert len(root.handlers) == count == 1
