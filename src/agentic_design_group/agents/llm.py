"""LLM-клиент поверх OpenRouter: протокол, реализация, утилиты."""

import asyncio
import json
import logging
import re
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI
from openai import ContentFilterFinishReasonError, LengthFinishReasonError
from pydantic import BaseModel, SecretStr, ValidationError

from agentic_design_group.core.config import AppConfig

logger = logging.getLogger(__name__)

# Уровень модели: "pm" - сильная модель (синтез, ТЗ), "agent" - быстрая
LLMTier = Literal["pm", "agent"]

# Закрытые блоки и незакрытый хвост (обрезанный вывод) до конца строки
_THINK_RE = re.compile(r"<think>(.*?)(?:</think>|\Z)", re.DOTALL)


class LLMOutputError(Exception):
    """Модель вернула ответ, который не удалось разобрать в нужную схему."""

    def __init__(self, message: str, tokens: int = 0) -> None:
        super().__init__(message)
        # Токены, потраченные на неудачный вызов (для учёта бюджета)
        self.tokens = tokens


class LLMTruncatedError(LLMOutputError):
    """Ответ обрезан по лимиту выходных токенов (finish_reason=length)."""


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


def _finish_reason(message: Any) -> str | None:
    """Причина завершения генерации из метаданных ответа (если есть)."""
    if not isinstance(message, BaseMessage):
        return None
    reason = message.response_metadata.get("finish_reason")
    return reason if isinstance(reason, str) else None


def _finish_error_tokens(error: BaseException) -> int:
    """Расход токенов из ошибки SDK о причине завершения (length/content_filter).

    ``completion`` есть не во всех версиях SDK (в openai 1.x у
    ContentFilterFinishReasonError его нет) и может быть без ``usage``; тогда
    расход берётся из HTTP-ответа, приложенного к ошибке.
    """
    completion = getattr(error, "completion", None)
    usage = getattr(completion, "usage", None)
    total = getattr(usage, "total_tokens", None)
    if isinstance(total, int):
        return total
    return _http_error_tokens(error)


def _http_error_tokens(error: BaseException) -> int:
    """Расход токенов из HTTP-ответа, который langchain-openai кладёт в ошибку."""
    response = getattr(error, "response", None)
    try:
        total = response.json()["usage"]["total_tokens"]  # type: ignore[union-attr]
    except (AttributeError, ValueError, KeyError, TypeError):
        return 0
    return total if isinstance(total, int) else 0


def _clean_response_content(error: BaseException) -> str | None:
    """Текст ответа из HTTP-ответа в ошибке, если ответ штатный.

    Штатный ответ: ровно один вариант, ``finish_reason == "stop"`` и нет поля
    ``error`` ни в теле, ни в варианте. Иначе (или если тела нет) - ``None``:
    ответ с ошибкой провайдера нельзя выдавать за успешный.
    """
    response = getattr(error, "response", None)
    try:
        body = response.json()  # type: ignore[union-attr]
        choices = body["choices"]
        if body.get("error") or not isinstance(choices, list) or len(choices) != 1:
            return None
        choice = choices[0]
        if choice.get("error") or choice.get("finish_reason") != "stop":
            return None
        content = choice["message"]["content"]
    except (AttributeError, ValueError, KeyError, TypeError):
        return None
    return content if isinstance(content, str) else None


def _recover_trailing[T: BaseModel](schema: type[T], error: ValueError) -> T | None:
    """Восстанавливает ответ, если модель дописала мусор после корректного JSON.

    Условия: ошибка pydantic ``json_invalid`` с сообщением ``trailing
    characters`` на корне (``loc == ()``), её ``input`` совпадает с текстом
    штатного ответа (см. ``_clean_response_content``). ``raw_decode`` лишь
    находит границу первого JSON-значения; срез валидируется через
    ``model_validate_json`` - по тем же правилам, что и штатный путь.
    Иначе возвращает ``None``.
    """
    if not isinstance(error, ValidationError):
        return None
    details = error.errors()
    if len(details) != 1:
        return None
    detail = details[0]
    if detail.get("type") != "json_invalid" or detail.get("loc") != ():
        return None
    if "trailing characters" not in detail.get("msg", ""):
        return None
    content = detail.get("input")
    if not isinstance(content, str) or content != _clean_response_content(error):
        return None
    start = len(content) - len(content.lstrip())
    try:
        _, end = json.JSONDecoder().raw_decode(content, start)
        return schema.model_validate_json(content[start:end])
    except ValueError:  # JSONDecodeError и ValidationError - подклассы ValueError
        return None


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
        """Вызов со структурированным выводом.

        Ошибка разбора или ответ, остановленный фильтром контента ->
        LLMOutputError; обрезка по лимиту токенов -> LLMTruncatedError. Если
        ответ получен, ошибка содержит число потраченных токенов.
        """
        limit = self._config.LLM_STRUCTURED_MAX_TOKENS
        truncated = (
            f"Ответ {schema.__name__} обрезан: достигнут лимит {limit} "
            "выходных токенов (увеличьте LLM_STRUCTURED_MAX_TOKENS)"
        )
        filtered = f"Ответ {schema.__name__} остановлен фильтром контента"
        runnable = self._model(tier, limit).with_structured_output(
            schema,
            method=self._config.LLM_STRUCTURED_METHOD,
            include_raw=True,
        )
        try:
            async with self._semaphore():
                result: Any = await runnable.ainvoke(list(messages))
        except LengthFinishReasonError as e:
            # json_schema: SDK бросает это до разбора, ответ доступен в ошибке
            raise LLMTruncatedError(truncated, tokens=_finish_error_tokens(e)) from e
        except ContentFilterFinishReasonError as e:
            # json_schema: ответ остановлен фильтром контента провайдера
            raise LLMOutputError(filtered, tokens=_finish_error_tokens(e)) from e
        except ValueError as e:
            # json_schema: SDK бросает ошибку валидации (pydantic/JSON) вместо
            # parsing_error; расход берём из HTTP-ответа, прикреплённого к ошибке
            recovered = _recover_trailing(schema, e)
            if recovered is not None:
                logger.warning(
                    "Ответ %s содержал лишние символы после JSON; хвост отброшен",
                    schema.__name__,
                )
                return LLMResult(value=recovered, tokens=_http_error_tokens(e))
            raise LLMOutputError(
                f"Не удалось разобрать ответ в {schema.__name__}: {e}",
                tokens=_http_error_tokens(e),
            ) from e
        raw = result.get("raw")
        tokens = extract_tokens(raw) if isinstance(raw, BaseMessage) else 0
        # function_calling: обрезка видна только в метаданных raw. Проверяем до
        # parsed: обрезанные аргументы иногда всё же проходят валидацию схемы
        finish_reason = _finish_reason(raw)
        if finish_reason == "length":
            raise LLMTruncatedError(truncated, tokens=tokens)
        if finish_reason == "content_filter":
            raise LLMOutputError(filtered, tokens=tokens)
        parsed = result.get("parsed")
        if parsed is None:
            error = result.get("parsing_error")
            raise LLMOutputError(
                f"Не удалось разобрать ответ в {schema.__name__}: {error}",
                tokens=tokens,
            ) from (error if isinstance(error, BaseException) else None)
        return LLMResult(value=parsed, tokens=tokens)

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
