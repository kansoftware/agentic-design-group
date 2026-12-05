from langchain_openai import ChatOpenAI

from agentic_design_group.core.config import get_config


def get_llm(is_pm: bool = False, max_tokens: int | None = None):
    """
    Создание экземпляра ChatOpenAI, настроенного на OpenRouter.
    Если is_pm=True, используется модель Pro, иначе Flash.
    """
    config = get_config()
    model_name = config.PM_LLM_MODEL if is_pm else config.DEFAULT_LLM_MODEL
    
    return ChatOpenAI(
        model=model_name,
        api_key=config.require_api_key(),
        base_url="https://openrouter.ai/api/v1",
        temperature=0.3, # Низкая температура для более детерминированных ответов
        max_tokens=max_tokens or config.LLM_DEFAULT_MAX_TOKENS, # type: ignore[call-arg]
        # Добавляем заголовки для OpenRouter (опционально, но полезно)
        default_headers={
            "HTTP-Referer": "https://github.com/agentic-design-group",
            "X-Title": "Agentic Design Group MVP"
        }
    )
