"""LLM-клиент поверх OpenRouter: протокол, реализация, утилиты."""

import asyncio
import logging
import re
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from agentic_design_group.core.config import AppConfig

logger = logging.getLogger(__name__)

# Уровень модели: "pm" - сильная модель (синтез, ТЗ), "agent" - быстрая
LLMTier = Literal["pm", "agent"]

# Закрытые блоки и незакрытый хвост (обрезанный вывод) до конца строки
_THINK_RE = re.compile(r"<think>(.*?)(?:</think>|\Z)", re.DOTALL)


class LLMOutputError(Exception):
    """Модель вернула ответ, который не удалось разобрать в нужную схему."""


@dataclass(frozen=True)
class LLMResult[T]:
    """Результат вызова LLM: значение и число потраченных токенов."""

    value: T
    tokens: int


class LLMClient(Protocol):
    """Интерфейс LLM-клиента, от которого зависят узлы графа."""

    async def structured[T: BaseModel](
        self, tier: LLMTier, schema: type[T], messages: Sequence[BaseMessage]
    ) -> LLMResult[T]:
        """Вызов со структурированным выводом по pydantic-схеме."""
        ...

    async def text(
        self,
        tier: LLMTier,
        messages: Sequence[BaseMessage],
        max_tokens: int | None = None,
    ) -> LLMResult[str]:
        """Вызов с текстовым ответом (max_tokens - необязательный лимит)."""
        ...

    async def aclose(self) -> None:
        """Освобождает ресурсы текущего цикла событий (соединения, семафоры)."""
        ...


def strip_think(text: str) -> str:
    """Удаляет блоки `<think>...</think>`; рассуждения пишет в лог (DEBUG)."""
    for reasoning in _THINK_RE.findall(text):
        logger.debug("Рассуждения модели: %s", reasoning.strip())
    return _THINK_RE.sub("", text).strip()


def extract_tokens(message: BaseMessage) -> int:
    """Возвращает суммарное число токенов из usage_metadata (или 0)."""
    if not isinstance(message, AIMessage) or message.usage_metadata is None:
        return 0
    return int(message.usage_metadata.get("total_tokens", 0))


class OpenRouterClient:
    """Реализация LLMClient через ChatOpenAI, настроенный на OpenRouter.

    Повторы и тайм-ауты делает сам SDK (`max_retries`, `timeout`), а число
    параллельных запросов ограничивает семафор. Семафор и модели `ChatOpenAI`
    создаются для каждого запущенного цикла событий: Streamlit вызывает
    `asyncio.run` на каждый rerun, а семафор и асинхронный httpx-клиент
    модели привязаны к первому циклу и после его закрытия не работают
    ("Event loop is closed").
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        # Ключ проверяем сразу, чтобы ошибка проявилась при создании клиента
        self._api_key = SecretStr(config.require_api_key())
        self._models: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, dict[tuple[LLMTier, int], ChatOpenAI]
        ] = weakref.WeakKeyDictionary()
        self._semaphores: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = weakref.WeakKeyDictionary()

    async def aclose(self) -> None:
        """Закрывает модели и семафор текущего цикла и убирает их из кэшей.

        Вызывать нужно внутри того же `asyncio.run`, где делались запросы:
        значения кэшей сильно ссылаются на цикл (транспорты httpx, семафор),
        поэтому без явной очистки каждый раунд оставлял бы открытые сокеты
        и закрытые циклы. Закрывается только асинхронный клиент модели
        (`root_async_client`, он принадлежит модели). Синхронный `root_client`
        не трогаем: langchain-openai кэширует его на весь процесс и делит между
        всеми моделями с одинаковыми `base_url`/`timeout`, а мы его не
        используем. Сбой закрытия одной модели не мешает закрыть остальные.
        Клиент остаётся пригодным для следующих циклов.
        """
        loop = asyncio.get_running_loop()
        models = self._models.pop(loop, {})
        self._semaphores.pop(loop, None)
        for model in models.values():
            try:
                await model.root_async_client.close()
            except Exception:  # noqa: BLE001 - сбой закрытия не должен ронять раунд
                logger.warning("Не удалось закрыть клиент модели", exc_info=True)

    def _semaphore(self) -> asyncio.Semaphore:
        """Семафор текущего цикла событий (создаётся при первом обращении).

        Ключ - цикл текущего потока, поэтому гонка между потоками безвредна.
        """
        loop = asyncio.get_running_loop()
        semaphore = self._semaphores.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self._config.LLM_MAX_CONCURRENCY)
            self._semaphores[loop] = semaphore
        return semaphore

    def _model(self, tier: LLMTier, max_tokens: int | None = None) -> ChatOpenAI:
        """Возвращает модель для уровня и лимита токенов.

        Кэш ведётся отдельно для каждого запущенного цикла событий, поэтому
        метод вызывается только из корутин. Клиент общий для потоков, но ключ
        кэша - цикл потока, так что гонка get/set между потоками безвредна.
        """
        config = self._config
        limit = max_tokens or config.LLM_DEFAULT_MAX_TOKENS
        key = (tier, limit)
        loop = asyncio.get_running_loop()
        models = self._models.setdefault(loop, {})
        model = models.get(key)
        if model is None:
            model = ChatOpenAI(
                model=config.PM_LLM_MODEL if tier == "pm" else config.DEFAULT_LLM_MODEL,
                api_key=self._api_key,
                base_url=config.OPENROUTER_BASE_URL,
                temperature=config.LLM_TEMPERATURE,
                max_completion_tokens=limit,
                max_retries=config.LLM_MAX_RETRIES,
                timeout=config.LLM_TIMEOUT,
                default_headers={
                    "HTTP-Referer": "https://github.com/agentic-design-group",
                    "X-Title": "Agentic Design Group MVP",
                },
            )
            models[key] = model
        return model

    async def structured[T: BaseModel](
        self,
        tier: LLMTier,
        schema: type[T],
        messages: Sequence[BaseMessage],
    ) -> LLMResult[T]:
        """Вызов со структурированным выводом; ошибка разбора -> LLMOutputError."""
        runnable = self._model(tier).with_structured_output(
            schema,
            method=self._config.LLM_STRUCTURED_METHOD,
            include_raw=True,
        )
        async with self._semaphore():
            result: Any = await runnable.ainvoke(list(messages))
        parsed = result.get("parsed")
        if parsed is None:
            error = result.get("parsing_error")
            raise LLMOutputError(
                f"Не удалось разобрать ответ в {schema.__name__}: {error}"
            ) from (error if isinstance(error, BaseException) else None)
        return LLMResult(value=parsed, tokens=extract_tokens(result["raw"]))

    async def text(
        self,
        tier: LLMTier,
        messages: Sequence[BaseMessage],
        max_tokens: int | None = None,
    ) -> LLMResult[str]:
        """Текстовый вызов; блоки `<think>` вырезаются из ответа."""
        model = self._model(tier, max_tokens)
        async with self._semaphore():
            message = await model.ainvoke(list(messages))
        return LLMResult(
            value=strip_think(str(message.text)), tokens=extract_tokens(message)
        )
