"""Общие фикстуры тестов."""

from collections.abc import Iterator

import pytest

from agentic_design_group.core.config import AppConfig, get_config


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Изолирует тесты от окружения: чистит переменные и кэш get_config()."""
    for name in AppConfig.model_fields:
        monkeypatch.delenv(name, raising=False)
    get_config.cache_clear()
    yield
    get_config.cache_clear()
