# Реестр MCP серверов для использования агентами

MCP_SERVERS = {
    "filesystem": {
        "url": "http://localhost:8001/sse",
        "transport": "sse",
        "description": "Доступ к локальной файловой системе проекта",
        "tools": ["read_file", "list_directory", "write_file"],
    },
    "web_search": {
        "url": "http://localhost:8002/sse",
        "transport": "sse",
        "description": "Поиск в интернете (Brave Search / Google Search)",
        "tools": ["search", "fetch_page"],
    },
    "github": {
        "url": "http://localhost:8003/sse",
        "transport": "sse",
        "description": "Интеграция с репозиториями GitHub",
        "tools": ["search_repos", "get_readme", "get_file_contents"],
    },
}
