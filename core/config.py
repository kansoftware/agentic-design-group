import os
from dotenv import load_dotenv

# Загрузка переменных окружения из .env файла
load_dotenv()

class Config:
    """Конфигурация приложения."""
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    # Модель по умолчанию (Gemini 3 Flash)
    DEFAULT_LLM_MODEL = os.getenv("DEFAULT_LLM_MODEL", "google/gemini-3-flash-preview")
    # Модель для PM (Gemini 3.1 Pro)
    PM_LLM_MODEL = os.getenv("PM_LLM_MODEL", "google/gemini-3.1-pro-preview")
    # URL для подключения к базе данных PostgreSQL
    POSTGRES_URL = os.getenv("POSTGRES_URL", "postgresql://user:pass@localhost:5432/agentic_design")
    # URL сервиса для генерации эмбеддингов
    EMBEDDING_SERVICE_URL = os.getenv("EMBEDDING_SERVICE_URL", "http://192.168.2.3:8002/embed")
