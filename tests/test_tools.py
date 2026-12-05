"""Тесты пакета tools (загрузчик MCP-инструментов)."""

import mcp

from agentic_design_group.tools.loader import get_mcp_tools


def test_mcp_resolves_to_pypi_package() -> None:
    """`import mcp` должен указывать на PyPI-пакет, а не на локальный."""
    assert "agentic_design_group" not in (mcp.__file__ or "")


async def test_unknown_server_returns_empty_list() -> None:
    """Неизвестный сервер даёт пустой список инструментов."""
    assert await get_mcp_tools(["unknown"]) == []
