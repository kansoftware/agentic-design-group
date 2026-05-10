from langchain_mcp_adapters.client import MultiServerMCPClient
from .registry import MCP_SERVERS

async def get_mcp_tools(server_names: list[str]) -> list:
    """
    Загрузка инструментов из указанных MCP серверов.
    
    Args:
        server_names (list[str]): Список имен серверов из MCP_SERVERS.
        
    Returns:
        list: Список инструментов (tools), совместимых с LangChain.
    """
    # Выбираем только активные и существующие серверы и фильтруем параметры для подключения
    connections = {
        name: {k: v for k, v in MCP_SERVERS[name].items() if k in ["url", "transport", "command", "args", "env", "cwd"]}
        for name in server_names if name in MCP_SERVERS
    }
    
    if not connections:
        return []
        
    try:
        # Инициализация клиента для нескольких серверов
        # В версии 0.1.0 MultiServerMCPClient не является контекстным менеджером
        client = MultiServerMCPClient(connections=connections)  # type: ignore[arg-type]
        tools = await client.get_tools()
        return tools
    except Exception as e:
        # В случае ошибки возвращаем пустой список и выводим предупреждение
        print(f"Предупреждение: Не удалось загрузить инструменты MCP: {e}")
        return []
