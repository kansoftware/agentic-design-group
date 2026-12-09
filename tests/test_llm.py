"""Тесты LLM-клиента: утилиты, OpenRouterClient и FakeLLMClient."""

import asyncio
import gc
import json
import logging
import os
import threading
import time
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from agentic_design_group.agents import llm as llm_module
from agentic_design_group.agents.llm import (
    LLMClient,
    LLMOutputError,
    LLMResult,
    OpenRouterClient,
    extract_tokens,
    strip_think,
)
from agentic_design_group.core.config import AppConfig
from agentic_design_group.core.schemas import AgentOutput, SynthesisOutput
from tests.fakes import FakeLLMClient


class Answer(BaseModel):
    """Простая схема для проверки структурированного вывода."""

    text: str


def make_config(**kwargs: Any) -> AppConfig:
    """Конфигурация без чтения .env и с тестовым ключом."""
    return AppConfig(OPENROUTER_API_KEY="k", _env_file=None, **kwargs)  # type: ignore[call-arg,arg-type]


class FakeStructured:
    """Подмена результата with_structured_output (Runnable)."""

    def __init__(self, owner: "FakeModel") -> None:
        self.owner = owner

    async def ainvoke(self, messages: Any) -> dict[str, Any]:
        await self.owner.step()
        return self.owner.structured_result


class FakeModel:
    """Подмена ChatOpenAI: считает одновременные вызовы, спит и отвечает."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.active = 0
        self.peak = 0
        self.content: Any = "ответ"
        self.structured_result: dict[str, Any] = {
            "raw": AIMessage(content="", usage_metadata=_usage(7)),
            "parsed": Answer(text="ok"),
            "parsing_error": None,
        }
        self.structured_kwargs: dict[str, Any] = {}

    async def step(self) -> None:
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.active -= 1

    async def ainvoke(self, messages: Any) -> AIMessage:
        await self.step()
        return AIMessage(content=self.content, usage_metadata=_usage(5))

    def with_structured_output(self, schema: Any, **kwargs: Any) -> FakeStructured:
        self.structured_kwargs = {"schema": schema, **kwargs}
        return FakeStructured(self)


def _usage(total: int) -> Any:
    return {"input_tokens": total - 1, "output_tokens": 1, "total_tokens": total}


def patch_model(client: OpenRouterClient, model: FakeModel) -> None:
    """Подменяет фабрику моделей клиента."""
    client._model = lambda tier, max_tokens=None: model  # type: ignore[method-assign,assignment,return-value]


MESSAGES: list[BaseMessage] = [HumanMessage(content="привет")]


class TestStripThink:
    def test_without_block(self) -> None:
        assert strip_think("просто текст") == "просто текст"

    def test_single_block(self) -> None:
        assert strip_think("<think>размышляю</think>Ответ") == "Ответ"

    def test_multiple_and_multiline(self) -> None:
        text = "<think>a\nb</think>Один <think>c</think>Два"
        assert strip_think(text) == "Один Два"

    def test_unclosed_trailing_block(self) -> None:
        assert strip_think("Ответ<think>обрезано на полусло") == "Ответ"

    def test_unclosed_block_logged_at_debug(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            strip_think("<think>хвост")
        assert any("хвост" in r.message for r in caplog.records)

    def test_logs_reasoning_at_debug(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.DEBUG):
            strip_think("<think>секрет</think>x")
        assert any("секрет" in r.message for r in caplog.records)
        assert all(r.levelno == logging.DEBUG for r in caplog.records)

    def test_no_warning_without_reasoning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            strip_think("текст")
        assert not caplog.records


class TestExtractTokens:
    def test_with_usage(self) -> None:
        assert extract_tokens(AIMessage(content="x", usage_metadata=_usage(42))) == 42

    def test_without_usage(self) -> None:
        assert extract_tokens(AIMessage(content="x")) == 0

    def test_non_ai_message(self) -> None:
        assert extract_tokens(HumanMessage(content="x")) == 0


def _completion_body() -> bytes:
    """Минимальный ответ chat.completion в формате OpenAI."""
    return json.dumps(
        {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "привет"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    ).encode()


@contextmanager
def local_llm_server() -> Iterator[str]:
    """Локальный HTTP-сервер (keep-alive), отвечающий как OpenAI; даёт base_url."""
    body = _completion_body()

    class Handler(BaseHTTPRequestHandler):
        # keep-alive: соединение остаётся в пуле httpx, привязанном к циклу
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802 - имя задано http.server
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class TestOpenRouterClient:
    def test_requires_api_key(self) -> None:
        with pytest.raises(ValueError):
            OpenRouterClient(AppConfig(_env_file=None))  # type: ignore[call-arg]

    async def test_model_cache_and_tiers(self) -> None:
        config = make_config(PM_LLM_MODEL="pm-model", DEFAULT_LLM_MODEL="agent-model")
        client = OpenRouterClient(config)
        pm = client._model("pm", 100)
        assert pm is client._model("pm", 100)
        assert pm is not client._model("pm", 200)
        assert pm is not client._model("agent", 100)
        assert pm.model_name == "pm-model"
        assert client._model("agent", 100).model_name == "agent-model"
        assert pm.max_retries == config.LLM_MAX_RETRIES
        assert pm.max_tokens == 100

    async def test_default_max_tokens(self) -> None:
        config = make_config()
        client = OpenRouterClient(config)
        assert client._model("agent").max_tokens == config.LLM_DEFAULT_MAX_TOKENS

    def test_models_are_created_per_event_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Модель не переиспользуется между циклами, а внутри цикла - да."""
        created: list[object] = []

        def fake_chat_openai(**kwargs: Any) -> object:
            model = object()
            created.append(model)
            return model

        monkeypatch.setattr(llm_module, "ChatOpenAI", fake_chat_openai)
        client = OpenRouterClient(make_config())

        async def get_models() -> tuple[object, object]:
            return client._model("agent", 100), client._model("agent", 100)

        first_a, first_b = asyncio.run(get_models())
        second_a, second_b = asyncio.run(get_models())

        assert first_a is first_b
        assert second_a is second_b
        assert first_a is not second_a
        assert len(created) == 2

    def test_real_http_in_two_consecutive_loops(self) -> None:
        """Один клиент работает в нескольких asyncio.run подряд (локальный сервер)."""
        with local_llm_server() as base_url:
            client = OpenRouterClient(
                make_config(OPENROUTER_BASE_URL=base_url, LLM_MAX_RETRIES=0)
            )

            async def call() -> LLMResult[str]:
                try:
                    return await client.text("agent", MESSAGES)
                finally:
                    await client.aclose()

            for _ in range(2):
                result = asyncio.run(call())
                assert result.value == "привет"
                assert result.tokens == 2

    @pytest.mark.skipif(
        not os.path.isdir("/proc/self/fd"), reason="нужен /proc (Linux)"
    )
    def test_aclose_releases_sockets_and_loop_entries(self) -> None:
        """Регрессия утечки: после раундов с aclose сокеты и циклы не копятся."""
        with local_llm_server() as base_url:
            client = OpenRouterClient(
                make_config(
                    OPENROUTER_BASE_URL=base_url,
                    LLM_MAX_RETRIES=0,
                    LLM_MAX_CONCURRENCY=4,
                )
            )
            loops: list[weakref.ref[asyncio.AbstractEventLoop]] = []

            async def one_round() -> None:
                loops.append(weakref.ref(asyncio.get_running_loop()))
                try:
                    # Параллельных вызовов больше, чем слотов семафора
                    results = await asyncio.gather(
                        *(client.text("agent", MESSAGES) for _ in range(10))
                    )
                    assert all(r.value == "привет" for r in results)
                finally:
                    await client.aclose()

            def open_fds() -> int:
                # Сервер закрывает свои концы соединений асинхронно
                time.sleep(0.3)
                gc.collect()
                return len(os.listdir("/proc/self/fd"))

            asyncio.run(one_round())  # прогрев (первые импорты, ssl и т.п.)
            baseline = open_fds()
            for _ in range(5):
                asyncio.run(one_round())
            after = open_fds()

            assert after - baseline <= 2
            assert len(client._models) == 0
            assert len(client._semaphores) == 0
            assert all(ref() is None for ref in loops)

    async def test_aclose_swallows_close_errors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = OpenRouterClient(make_config())
        model = client._model("agent")

        async def fail() -> None:
            raise OSError("сбой закрытия")

        model.root_async_client.close = fail  # type: ignore[method-assign]
        with caplog.at_level(logging.WARNING):
            await client.aclose()
        assert "Не удалось закрыть клиент модели" in caplog.text

    async def test_aclose_does_not_close_shared_sync_client(self) -> None:
        """Общий кэшированный sync-клиент langchain-openai остаётся рабочим."""
        config = make_config()
        client = OpenRouterClient(config)
        client._model("agent")
        await client.aclose()

        fresh = ChatOpenAI(
            model="x",
            api_key=SecretStr("k"),
            base_url=config.OPENROUTER_BASE_URL,
            timeout=config.LLM_TIMEOUT,
            max_retries=config.LLM_MAX_RETRIES,
        )
        assert fresh.root_client._client.is_closed is False

    async def test_aclose_closes_all_models_even_if_one_fails(self) -> None:
        client = OpenRouterClient(make_config())
        first = client._model("agent", 100)
        second = client._model("pm", 200)
        closed: list[str] = []

        async def fail() -> None:
            raise OSError("сбой закрытия")

        async def ok() -> None:
            closed.append("second")

        first.root_async_client.close = fail  # type: ignore[method-assign]
        second.root_async_client.close = ok  # type: ignore[method-assign]
        await client.aclose()

        assert closed == ["second"]

    async def test_aclose_is_idempotent_and_client_stays_usable(self) -> None:
        client = OpenRouterClient(make_config())
        await client.aclose()
        await client.aclose()
        assert client._model("agent") is not None

    async def test_text_strips_think(self) -> None:
        client = OpenRouterClient(make_config())
        model = FakeModel()
        model.content = "<think>мысли</think>Готово"
        patch_model(client, model)
        result = await client.text("agent", MESSAGES)
        assert result == LLMResult(value="Готово", tokens=5)

    async def test_structured_ok(self) -> None:
        client = OpenRouterClient(make_config(LLM_STRUCTURED_METHOD="function_calling"))
        model = FakeModel()
        patch_model(client, model)
        result = await client.structured("agent", Answer, MESSAGES)
        assert result.value == Answer(text="ok")
        assert result.tokens == 7
        assert model.structured_kwargs == {
            "schema": Answer,
            "method": "function_calling",
            "include_raw": True,
        }

    async def test_structured_parsing_error(self) -> None:
        client = OpenRouterClient(make_config())
        model = FakeModel()
        model.structured_result = {
            "raw": AIMessage(content="плохо"),
            "parsed": None,
            "parsing_error": ValueError("битый JSON"),
        }
        patch_model(client, model)
        with pytest.raises(LLMOutputError, match="битый JSON"):
            await client.structured("agent", Answer, MESSAGES)

    async def test_structured_parsed_none_without_error(self) -> None:
        client = OpenRouterClient(make_config())
        model = FakeModel()
        model.structured_result = {
            "raw": AIMessage(content=""),
            "parsed": None,
            "parsing_error": None,
        }
        patch_model(client, model)
        with pytest.raises(LLMOutputError):
            await client.structured("agent", Answer, MESSAGES)

    async def test_semaphore_limits_concurrency(self) -> None:
        client = OpenRouterClient(make_config(LLM_MAX_CONCURRENCY=2))
        model = FakeModel(delay=0.02)
        patch_model(client, model)
        await asyncio.gather(*(client.text("agent", MESSAGES) for _ in range(6)))
        assert model.peak == 2

    def test_same_client_in_consecutive_event_loops(self) -> None:
        """Семафор привязан к циклу: повторный asyncio.run не падает."""
        client = OpenRouterClient(make_config(LLM_MAX_CONCURRENCY=1))
        model = FakeModel(delay=0.001)
        patch_model(client, model)

        async def run() -> list[LLMResult[str]]:
            return list(
                await asyncio.gather(
                    *(client.text("agent", MESSAGES) for _ in range(3))
                )
            )

        assert len(asyncio.run(run())) == 3
        assert len(asyncio.run(run())) == 3
        assert model.peak == 1

    @pytest.mark.parametrize("method", ["json_schema", "function_calling"])
    @pytest.mark.parametrize("schema", [AgentOutput, SynthesisOutput])
    async def test_real_schemas_build_structured_runnable(
        self, schema: type[BaseModel], method: str
    ) -> None:
        """LLM-схемы совместимы со строгим режимом (офлайн-сборка раннабла)."""
        client = OpenRouterClient(make_config())
        runnable = client._model("agent").with_structured_output(
            schema,
            method=method,  # type: ignore[arg-type]
            include_raw=True,
        )
        assert runnable is not None


class TestFakeLLMClient:
    def test_satisfies_protocol(self) -> None:
        client: LLMClient = FakeLLMClient(responses={})
        assert client is not None

    async def test_value_callable_and_records_calls(self) -> None:
        fake = FakeLLMClient(
            responses={
                ("agent", Answer): lambda msgs: Answer(text=str(msgs[0].content)),
                ("pm", str): "# PRD",
            }
        )
        a = await fake.structured("agent", Answer, MESSAGES)
        t = await fake.text("pm", MESSAGES)
        assert a.value == Answer(text="привет")
        assert t.value == "# PRD"
        assert a.tokens == t.tokens == 100
        assert [(c.tier, c.schema) for c in fake.calls] == [
            ("agent", Answer),
            ("pm", str),
        ]
        assert fake.calls[0].messages == MESSAGES
        assert fake.count("agent", Answer) == 1
        assert fake.count("pm", str) == 1
        assert fake.count("pm", Answer) == 0

    async def test_exception_is_raised_and_call_recorded(self) -> None:
        fake = FakeLLMClient(responses={("agent", Answer): LLMOutputError("плохо")})
        with pytest.raises(LLMOutputError):
            await fake.structured("agent", Answer, MESSAGES)
        assert fake.count("agent", Answer) == 1

    async def test_missing_response_raises(self) -> None:
        fake = FakeLLMClient(responses={})
        with pytest.raises(KeyError):
            await fake.text("pm", MESSAGES)

    async def test_callable_may_raise_per_call(self) -> None:
        def respond(msgs: Any) -> Answer:
            raise LLMOutputError("x")

        fake = FakeLLMClient(responses={("agent", Answer): respond})
        with pytest.raises(LLMOutputError):
            await fake.structured("agent", Answer, MESSAGES)

    async def test_custom_tokens(self) -> None:
        fake = FakeLLMClient(responses={("pm", str): "x"}, tokens_per_call=7)
        assert (await fake.text("pm", MESSAGES)).tokens == 7

    async def test_max_tokens_via_protocol_is_recorded(self) -> None:
        fake = FakeLLMClient(responses={("pm", str): "# ТЗ"})
        client: LLMClient = fake
        await client.text("pm", MESSAGES, max_tokens=16384)
        await client.text("pm", MESSAGES)
        assert [c.max_tokens for c in fake.calls] == [16384, None]


class TestOpenRouterClientMaxTokens:
    async def test_text_passes_max_tokens_to_model(self) -> None:
        client = OpenRouterClient(make_config())
        seen: list[tuple[str, int | None]] = []
        model = FakeModel()

        def fake_model(tier: str, max_tokens: int | None = None) -> FakeModel:
            seen.append((tier, max_tokens))
            return model

        client._model = fake_model  # type: ignore[method-assign,assignment]
        await client.text("pm", MESSAGES, max_tokens=999)
        assert seen == [("pm", 999)]
