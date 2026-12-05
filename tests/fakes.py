"""Тестовый двойник LLM-клиента для тестов графа и узлов."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from agentic_design_group.agents.llm import LLMResult, Tier

# Ключ ответа: (уровень модели, схема или str для текстового вызова)
ResponseKey = tuple[Tier, type[Any]]
# Значение ответа: готовое значение, функция от сообщений или исключение
Response = Any


@dataclass(frozen=True)
class Call:
    """Запись об одном вызове клиента."""

    tier: Tier
    schema: type[Any]
    messages: Sequence[BaseMessage]


class FakeLLMClient:
    """Реализация протокола LLMClient с заранее заданными ответами.

    Значение в `responses` может быть:
    - экземпляром Exception - он будет выброшен;
    - вызываемым объектом - ему передаются сообщения, результат
      (или выброшенное исключение) используется как ответ;
    - любым другим значением - возвращается как есть.
    Для текстовых вызовов в ключе используется `str`.
    """

    def __init__(
        self,
        responses: dict[ResponseKey, Response],
        tokens_per_call: int = 100,
    ) -> None:
        self.responses = responses
        self.tokens_per_call = tokens_per_call
        self.calls: list[Call] = []

    def count(self, tier: Tier, schema: type[Any]) -> int:
        """Число вызовов с данным уровнем и схемой."""
        return sum(1 for c in self.calls if c.tier == tier and c.schema is schema)

    def _respond(
        self, tier: Tier, schema: type[Any], messages: Sequence[BaseMessage]
    ) -> Any:
        self.calls.append(Call(tier, schema, messages))
        try:
            response = self.responses[(tier, schema)]
        except KeyError:
            raise KeyError(
                f"FakeLLMClient: нет ответа для {(tier, schema.__name__)}"
            ) from None
        if isinstance(response, BaseException):
            raise response
        if callable(response) and not isinstance(response, type):
            return response(messages)
        return response

    async def structured[T: BaseModel](
        self, tier: Tier, schema: type[T], messages: Sequence[BaseMessage]
    ) -> LLMResult[T]:
        """Возвращает заданный структурированный ответ."""
        value: T = self._respond(tier, schema, messages)
        return LLMResult(value=value, tokens=self.tokens_per_call)

    async def text(self, tier: Tier, messages: Sequence[BaseMessage]) -> LLMResult[str]:
        """Возвращает заданный текстовый ответ."""
        value: str = self._respond(tier, str, messages)
        return LLMResult(value=value, tokens=self.tokens_per_call)


__all__ = ["Call", "FakeLLMClient", "ResponseKey"]
