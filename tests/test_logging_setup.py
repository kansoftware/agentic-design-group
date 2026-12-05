"""Тесты настройки логирования."""

import logging

from agentic_design_group.logging_setup import configure_logging


def test_configure_logging_idempotent() -> None:
    """Повторный вызов не дублирует обработчики корневого логгера."""
    root = logging.getLogger()
    configure_logging()
    count = len(root.handlers)
    configure_logging("DEBUG")
    assert len(root.handlers) == count
    assert count >= 1
