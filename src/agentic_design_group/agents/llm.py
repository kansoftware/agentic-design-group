from langchain_openai import ChatOpenAI

from agentic_design_group.core.config import Config


def get_llm(is_pm: bool = False, max_tokens: int | None = None):
    """
    Создание экземпляра ChatOpenAI, настроенного на OpenRouter.
    Если is_pm=True, используется модель Pro, иначе Flash.
    """
    model_name = Config.PM_LLM_MODEL if is_pm else Config.DEFAULT_LLM_MODEL
    
    return ChatOpenAI(
        model=model_name,
        api_key=Config.OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.3, # Низкая температура для более детерминированных ответов
        max_tokens=max_tokens or Config.LLM_DEFAULT_MAX_TOKENS, # type: ignore[call-arg]
        # Добавляем заголовки для OpenRouter (опционально, но полезно)
        default_headers={
            "HTTP-Referer": "https://github.com/agentic-design-group",
            "X-Title": "Agentic Design Group MVP"
        }
    )
