"""Тесты пакета tools: загрузчик MCP-инструментов (без сети)."""

import logging
from typing import Any

import mcp
import pytest

from agentic_design_group.tools import loader
from agentic_design_group.tools.registry import MCP_SERVERS


class FakeMCPClient:
    """Подмена MultiServerMCPClient: запоминает конфигурацию соединений."""

    last_connections: dict[str, dict[str, Any]] | None = None

    def __init__(self, *, connections: dict[str, dict[str, Any]]) -> None:
        type(self).last_connections = connections

    async def get_tools(self) -> list[str]:
        return ["tool-a", "tool-b"]


def test_mcp_resolves_to_pypi_package() -> None:
    """`import mcp` должен указывать на PyPI-пакет, а не на локальный."""
    assert "agentic_design_group" not in (mcp.__file__ or "")


async def test_unknown_server_returns_empty_list() -> None:
    """Неизвестный сервер даёт пустой список инструментов."""
    assert await loader.get_mcp_tools(["unknown"]) == []


async def test_load_tools_success_filters_connection_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(loader, "MultiServerMCPClient", FakeMCPClient)

    tools = await loader.get_mcp_tools(["filesystem"])

    assert tools == ["tool-a", "tool-b"]
    connections = FakeMCPClient.last_connections
    assert connections is not None
    assert set(connections) == {"filesystem"}
    # 'description' и 'tools' - служебные поля реестра, а не параметры соединения
    assert set(connections["filesystem"]) == {"url", "transport"}
    assert connections["filesystem"]["url"] == MCP_SERVERS["filesystem"]["url"]


async def test_load_tools_error_returns_empty_and_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class Broken(FakeMCPClient):
        async def get_tools(self) -> list[str]:
            raise ConnectionError("сервер недоступен")

    monkeypatch.setattr(loader, "MultiServerMCPClient", Broken)

    with caplog.at_level(logging.WARNING):
        tools = await loader.get_mcp_tools(["filesystem"])

    assert tools == []
    assert any(r.levelno == logging.WARNING for r in caplog.records)


async def test_load_tools_constructor_error_returns_empty(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*, connections: Any) -> Any:
        raise RuntimeError("не удалось создать клиента")

    monkeypatch.setattr(loader, "MultiServerMCPClient", broken)

    with caplog.at_level(logging.WARNING):
        assert await loader.get_mcp_tools(["filesystem"]) == []
    assert caplog.records
