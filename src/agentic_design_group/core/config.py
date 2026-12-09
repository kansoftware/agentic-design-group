"""Ленивая конфигурация приложения (pydantic-settings)."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Значение-заглушка из .env.example, которое считается незаданным ключом
_API_KEY_PLACEHOLDER = "your_api_key_here"


class AppConfig(BaseSettings):
    """Конфигурация приложения; значения берутся из окружения и `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    OPENROUTER_API_KEY: SecretStr = Field(
        default=SecretStr(""), description="API ключ для OpenRouter"
    )
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

    # Модели
    DEFAULT_LLM_MODEL: str = "google/gemini-3-flash-preview"
    PM_LLM_MODEL: str = "google/gemini-3.1-pro-preview"

    # Инфраструктура
    POSTGRES_URL: str = "postgresql://user:pass@localhost:5432/agentic_design"
    # Зарезервировано для RAG (пока не используется)
    EMBEDDING_SERVICE_URL: str = "http://localhost:8002/embed"

    # Параметры вызовов LLM
    LLM_MAX_RETRIES: int = Field(default=3, description="Повторы запросов к LLM")
    LLM_TIMEOUT: float = Field(default=120.0, description="Тайм-аут запроса, сек")
    LLM_MAX_CONCURRENCY: int = Field(
        default=4, description="Максимум параллельных запросов к LLM"
    )
    LLM_TEMPERATURE: float = 0.3
    LLM_DEFAULT_MAX_TOKENS: int = Field(
        default=8192, gt=0, description="Лимит токенов для обычных запросов"
    )
    LLM_FINAL_MAX_TOKENS: int = Field(
        default=16384, gt=0, description="Лимит токенов для генерации финального ТЗ"
    )
    LLM_STRUCTURED_MAX_TOKENS: int = Field(
        default=16384,
        gt=0,
        description=(
            "Лимит токенов для структурированных ответов агентов и синтеза "
            "(включая рассуждения модели)"
        ),
    )
    LLM_STRUCTURED_METHOD: Literal["json_schema", "function_calling"] = "json_schema"

    # Параметры раунда
    DEBATE_ENABLED: bool = Field(
        default=True, description="Включает фазу критики в раунде"
    )
    MAX_ROUNDS: int = 5
    TOKEN_BUDGET: int = 500_000
    HISTORY_MAX_MESSAGES: int = 10

    def require_api_key(self) -> str:
        """Возвращает API ключ или бросает ValueError, если он не задан."""
        value = self.OPENROUTER_API_KEY.get_secret_value()
        if not value or value == _API_KEY_PLACEHOLDER:
            raise ValueError("OPENROUTER_API_KEY must be set")
        return value


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Возвращает единый экземпляр конфигурации (создаётся при первом вызове)."""
    return AppConfig()
