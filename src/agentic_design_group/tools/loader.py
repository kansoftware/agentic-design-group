"""Загрузчик инструментов из MCP-серверов.

Заготовка на будущее: к агентам инструменты пока не подключены.
"""

import logging

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from agentic_design_group.tools.registry import MCP_SERVERS

logger = logging.getLogger(__name__)

# Параметры записи реестра, которые передаются клиенту подключения
_CONNECTION_KEYS = ("url", "transport", "command", "args", "env", "cwd")


async def get_mcp_tools(server_names: list[str]) -> list[BaseTool]:
    """
    Загрузка инструментов из указанных MCP серверов.

    Args:
        server_names: Список имён серверов из MCP_SERVERS.

    Returns:
        Список инструментов, совместимых с LangChain.
    """
    # Выбираем только существующие серверы и фильтруем параметры подключения
    connections = {
        name: {k: v for k, v in MCP_SERVERS[name].items() if k in _CONNECTION_KEYS}
        for name in server_names
        if name in MCP_SERVERS
    }

    if not connections:
        return []

    try:
        # MultiServerMCPClient не является контекстным менеджером
        client = MultiServerMCPClient(connections=connections)  # type: ignore[arg-type]
        return await client.get_tools()
    except Exception as e:
        # При ошибке возвращаем пустой список и пишем предупреждение в лог
        logger.warning("Не удалось загрузить инструменты MCP: %s", e)
        return []
