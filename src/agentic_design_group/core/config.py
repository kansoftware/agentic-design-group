from typing import Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    """Конфигурация приложения с использованием pydantic-settings."""
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        extra="ignore"
    )

    OPENROUTER_API_KEY: SecretStr = Field(default=SecretStr(""), description="API ключ для OpenRouter")
    
    # Модели
    DEFAULT_LLM_MODEL: str = "google/gemini-3-flash-preview"
    PM_LLM_MODEL: str = "google/gemini-3.1-pro-preview"
    
    # Инфраструктура
    POSTGRES_URL: str = "postgresql://user:pass@localhost:5432/agentic_design"
    EMBEDDING_SERVICE_URL: str = "http://localhost:8002/embed"
    
    # Задержки
    LLM_DELAY: float = Field(default=5.0, description="Задержка между запросами к LLM")

    # Лимиты токенов
    LLM_DEFAULT_MAX_TOKENS: int = Field(default=8192, description="Лимит токенов для обычных запросов")
    LLM_FINAL_MAX_TOKENS: int = Field(default=16384, description="Лимит токенов для генерации финального ТЗ")

    @field_validator("OPENROUTER_API_KEY", mode="before")
    @classmethod
    def validate_api_key(cls, v: Any) -> Any:
        if isinstance(v, SecretStr):
            val = v.get_secret_value()
        elif isinstance(v, str):
            val = v
        else:
            val = str(v)
            
        if not val or val == "your_api_key_here":
            raise ValueError("OPENROUTER_API_KEY must be set in .env file")
        return v

# Инстанс конфигурации для использования в проекте
Config = AppConfig()
