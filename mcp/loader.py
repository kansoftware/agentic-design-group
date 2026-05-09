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
    # Выбираем только активные и существующие серверы
    servers = {name: MCP_SERVERS[name] for name in server_names if name in MCP_SERVERS}
    
    if not servers:
        return []
        
    try:
        # Инициализация клиента для нескольких серверов
        async with MultiServerMCPClient(servers) as client:
            tools = client.get_tools()
        return tools
    except Exception as e:
        # В случае ошибки возвращаем пустой список и выводим предупреждение
        print(f"Предупреждение: Не удалось загрузить инструменты MCP: {e}")
        return []
