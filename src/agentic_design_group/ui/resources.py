"""Фабрики общих ресурсов UI (репозиторий, LLM-клиент, граф).

Построение репозитория и клиента вынесено в обычные функции ``create_*`` (их
можно тестировать без Streamlit), а ``get_*`` - тонкие обёртки с
``st.cache_resource``. Приложение обращается к ним через модуль
(``resources.get_graph()``), поэтому тесты подменяют обёртки на самом модуле.

``st.cache_resource`` не кэширует исключения: при ошибке (нет ключа API, БД
недоступна) фабрика будет вызвана повторно при следующем запуске скрипта.
"""

import logging
from typing import Any

import streamlit as st
from langgraph.graph.state import CompiledStateGraph

from agentic_design_group.agents.llm import OpenRouterClient
from agentic_design_group.core.config import AppConfig, get_config
from agentic_design_group.core.state import ProjectState
from agentic_design_group.db.repository import ProjectRepository, create_pool
from agentic_design_group.graph.builder import build_graph

logger = logging.getLogger(__name__)


def create_repository(config: AppConfig) -> ProjectRepository:
    """Создаёт пул и проверяет доступность БД.

    Схему приложение не применяет: у пользователя приложения может не быть прав
    на ``CREATE EXTENSION``. Схема создаётся командой ``agentic-design-init-db``.
    При ошибке пул закрывается, исключение пробрасывается вызывающему.
    """
    pool = create_pool(config.POSTGRES_URL)
    try:
        repository = ProjectRepository(pool)
        repository.check_connection()
    except Exception:
        pool.close()
        raise
    return repository


def create_client(config: AppConfig) -> OpenRouterClient:
    """Создаёт LLM-клиент; без ключа API бросает ``ValueError``."""
    return OpenRouterClient(config)


@st.cache_resource(show_spinner="Подключение к базе данных...")
def get_repository() -> ProjectRepository:
    """Репозиторий проектов (пул соединений живёт между запусками скрипта)."""
    return create_repository(get_config())


@st.cache_resource(show_spinner=False)
def get_client() -> OpenRouterClient:
    """LLM-клиент приложения."""
    return create_client(get_config())


@st.cache_resource(show_spinner=False)
def get_graph() -> CompiledStateGraph[ProjectState, Any, Any, Any]:
    """Скомпилированный граф раунда на общем LLM-клиенте."""
    config = get_config()
    return build_graph(get_client(), config)
