"""Тесты графа раунда: узлы, маршрутизация и сборка (FakeLLMClient, без сети)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import BaseMessage

from agentic_design_group.agents.llm import LLMTruncatedError
from agentic_design_group.agents.prompts import CRITIQUE_TASK, ROLE_PROMPTS
from agentic_design_group.core.config import AppConfig
from agentic_design_group.core.schemas import (
    AgentOutput,
    BlockDraft,
    DecisionDraft,
    KnowledgeGraphUpdate,
    QuestionDraft,
    SynthesisOutput,
)
from agentic_design_group.core.state import (
    AgentReport,
    OpenQuestion,
    ProjectState,
)
from agentic_design_group.core.types import AgentRole
from agentic_design_group.graph.builder import build_graph
from agentic_design_group.graph.routing import (
    route_after_analysis,
    route_after_synthesis,
    route_at_round_start,
)
from tests.fakes import FakeLLMClient, ResponseKey

ROLES: tuple[AgentRole, ...] = ("PM", "ARCHITECT", "UX", "QA")
AGENT_KEY: ResponseKey = ("agent", AgentOutput)
SYNTH_KEY: ResponseKey = ("pm", SynthesisOutput)
DOC_KEY: ResponseKey = ("pm", str)


# --- Помощники для построения конфигурации, состояния и ответов LLM ---


def make_config(**overrides: Any) -> AppConfig:
    """Конфигурация без чтения .env и ключа API."""
    return AppConfig(_env_file=None, **overrides)  # type: ignore[call-arg]


def make_state(**fields: Any) -> ProjectState:
    """Начальное состояние проекта для запуска раунда."""
    return ProjectState(project_id="p1", title="Тестовый проект", **fields)


def agent_output(analysis: str, questions: Sequence[str] = ()) -> AgentOutput:
    """Вывод агента с заданным анализом и вопросами."""
    return AgentOutput(
        analysis=analysis,
        knowledge_updates=KnowledgeGraphUpdate(),
        new_questions=[QuestionDraft(question=q, options=[]) for q in questions],
        concerns=[],
    )


def synthesis(
    *,
    ready: bool = False,
    questions: Sequence[str] = ("Кто пользователи?",),
    goals: str | None = "Цели проекта",
    decisions: Sequence[DecisionDraft] = (),
) -> SynthesisOutput:
    """Вывод синтеза; по умолчанию обновляет цели и задаёт один вопрос."""
    updates = KnowledgeGraphUpdate(
        business_goals=BlockDraft(text=goals, items=[]) if goals else None
    )
    return SynthesisOutput(
        knowledge_updates=updates,
        new_questions=[QuestionDraft(question=q, options=[]) for q in questions],
        decisions=list(decisions),
        ready_for_docgen=ready,
        summary="итог",
    )


def _content(message: BaseMessage) -> str:
    return str(message.content)


def role_of(messages: Sequence[BaseMessage]) -> AgentRole:
    """Определяет роль агента по системному промпту."""
    system = _content(messages[0])
    for role in ROLES:
        if ROLE_PROMPTS[role] in system:
            return role
    raise AssertionError("роль агента не найдена в системном промпте")


def is_critique(messages: Sequence[BaseMessage]) -> bool:
    """Фаза критики определяется по заданию в последнем сообщении."""
    return _content(messages[-1]).startswith(CRITIQUE_TASK[:30])


def default_agent(messages: Sequence[BaseMessage]) -> AgentOutput:
    """Ответ агента: анализ-<роль> на фазе анализа, критика-<роль> на критике."""
    prefix = "критика" if is_critique(messages) else "анализ"
    return agent_output(f"{prefix}-{role_of(messages)}")


def make_client(
    *,
    agent: Any = default_agent,
    synth: Any = None,
    doc: Any = "# Итоговое ТЗ\n\nТекст",
    tokens_per_call: int = 100,
) -> FakeLLMClient:
    """Клиент с ответами для агентов, синтеза и генерации документа."""
    responses: dict[ResponseKey, Any] = {
        AGENT_KEY: agent,
        SYNTH_KEY: synth if synth is not None else synthesis(),
        DOC_KEY: doc,
    }
    return FakeLLMClient(responses, tokens_per_call=tokens_per_call)


def dir_is_empty(path: Path) -> bool:
    """Каталог не содержит файлов (синхронный помощник для async-тестов)."""
    return not any(path.iterdir())


def critique_calls(client: FakeLLMClient) -> list[Sequence[BaseMessage]]:
    """Сообщения всех агентских вызовов фазы критики."""
    return [
        c.messages
        for c in client.calls
        if c.schema is AgentOutput and is_critique(c.messages)
    ]


# --- Тесты ---


class TestRound:
    async def test_normal_round_with_questions_ends_awaiting_user(self) -> None:
        client = make_client(
            synth=synthesis(questions=["Кто пользователи?", "Какой бюджет?"])
        )
        graph = build_graph(client, make_config())

        result = await graph.ainvoke(make_state())

        assert result["clarification_round"] == 1
        questions: list[OpenQuestion] = result["open_questions"]
        ids = [q.id for q in questions]
        assert len(ids) == 2
        assert len(set(ids)) == 2
        assert all(i.startswith("Q-") for i in ids)
        assert all(q.asked_by == "PM" for q in questions)
        assert result["current_phase"] == "clarification"
        assert result["generated_docs"] == {}
        assert result["knowledge_graph"].business_goals.text == "Цели проекта"
        assert client.count("pm", str) == 0

    async def test_decisions_are_appended_with_timestamp(self) -> None:
        decision = DecisionDraft(
            decision="Использовать Python",
            reason="команда знает",
            agreed_by=["PM", "ARCHITECT"],
            dissented_by=[],
        )
        client = make_client(synth=synthesis(decisions=[decision]))
        graph = build_graph(client, make_config())

        result = await graph.ainvoke(make_state())

        assert [d.decision for d in result["decision_log"]] == ["Использовать Python"]
        assert result["decision_log"][0].timestamp

    async def test_critique_receives_peer_reports(self) -> None:
        client = make_client()
        graph = build_graph(client, make_config(DEBATE_ENABLED=True))

        await graph.ainvoke(make_state())

        assert client.count("agent", AgentOutput) == 8
        critiques = critique_calls(client)
        assert len(critiques) == 4
        for messages in critiques:
            role = role_of(messages)
            text = " ".join(_content(m) for m in messages)
            for other in ROLES:
                if other == role:
                    assert f"анализ-{other}" not in text
                else:
                    assert f"анализ-{other}" in text

    async def test_debate_disabled_skips_critique(self) -> None:
        client = make_client()
        graph = build_graph(client, make_config(DEBATE_ENABLED=False))

        await graph.ainvoke(make_state())

        assert client.count("agent", AgentOutput) == 4
        assert critique_calls(client) == []
        assert client.count("pm", SynthesisOutput) == 1
        synth_text = _content(client.calls[-1].messages[-1])
        for role in ROLES:
            assert f"анализ-{role}" in synth_text

    async def test_synthesis_uses_critique_reports_when_debate_enabled(self) -> None:
        client = make_client()
        graph = build_graph(client, make_config(DEBATE_ENABLED=True))

        await graph.ainvoke(make_state())

        synth_calls = [c for c in client.calls if c.schema is SynthesisOutput]
        assert len(synth_calls) == 1
        text = _content(synth_calls[0].messages[-1])
        for role in ROLES:
            assert f"критика-{role}" in text
            assert f"анализ-{role}" not in text


class TestFailures:
    async def test_synthesis_error_does_not_count_round_or_generate_docs(
        self,
    ) -> None:
        # Регрессия Critical #2: ошибка синтеза не должна вести в doc_gen
        client = make_client(synth=RuntimeError("сбой синтеза"))
        graph = build_graph(client, make_config())

        result = await graph.ainvoke(make_state(clarification_round=2))

        assert result["last_error"]
        assert "сбой синтеза" in result["last_error"]
        assert result["clarification_round"] == 2
        assert result["current_phase"] == "clarification"
        assert result["generated_docs"] == {}
        assert client.count("pm", str) == 0

    async def test_all_agents_failed_skips_synthesis(self) -> None:
        client = make_client(agent=RuntimeError("API недоступен"))
        graph = build_graph(client, make_config())

        result = await graph.ainvoke(make_state())

        assert client.count("pm", SynthesisOutput) == 0
        assert client.count("pm", str) == 0
        assert result["last_error"].startswith("Все агенты завершились с ошибкой")
        assert "API недоступен" in result["last_error"]
        assert result["clarification_round"] == 0
        # Критика не запускается, если анализ не дал ни одного вывода
        assert result["critique_reports"] == []
        assert client.count("agent", AgentOutput) == 4

    async def test_empty_error_text_is_not_empty_in_report(self) -> None:
        client = make_client(agent=ValueError())
        graph = build_graph(client, make_config(DEBATE_ENABLED=False))

        result = await graph.ainvoke(make_state())

        reports: list[AgentReport] = result["analysis_reports"]
        assert len(reports) == 4
        assert all(r.error == "ValueError: " for r in reports)

    async def test_one_agent_failed_synthesis_gets_three_reports(self) -> None:
        def flaky(messages: Sequence[BaseMessage]) -> AgentOutput:
            if role_of(messages) == "QA":
                raise RuntimeError("QA упал")
            return default_agent(messages)

        client = make_client(agent=flaky, synth=synthesis(questions=[]))
        graph = build_graph(client, make_config(DEBATE_ENABLED=False))

        result = await graph.ainvoke(make_state())

        assert client.count("pm", SynthesisOutput) == 1
        text = _content(client.calls[-1].messages[-1])
        for role in ("PM", "ARCHITECT", "UX"):
            assert f"анализ-{role}" in text
        assert "анализ-QA" not in text
        errors = [r for r in result["analysis_reports"] if r.error]
        assert [r.role for r in errors] == ["QA"]
        assert result["clarification_round"] == 1
        assert result["last_error"] is None


class TestCritiqueFallback:
    async def test_all_critiques_failed_synthesis_uses_analysis_reports(
        self,
    ) -> None:
        def agent(messages: Sequence[BaseMessage]) -> AgentOutput:
            if is_critique(messages):
                raise RuntimeError("критика упала")
            return default_agent(messages)

        client = make_client(agent=agent, synth=synthesis(questions=[]))
        graph = build_graph(client, make_config(DEBATE_ENABLED=True))

        result = await graph.ainvoke(make_state())

        assert client.count("pm", SynthesisOutput) == 1
        text = _content(client.calls[-1].messages[-1])
        for role in ROLES:
            assert f"анализ-{role}" in text
        assert result["clarification_round"] == 1
        assert result["last_error"] is None


class TestDocGen:
    async def test_ready_without_questions_generates_docs_without_disk_write(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        client = make_client(synth=synthesis(ready=True, questions=[]))
        graph = build_graph(client, make_config())

        result = await graph.ainvoke(make_state())

        assert result["current_phase"] == "completed"
        assert result["generated_docs"]["PRD.md"] == "# Итоговое ТЗ\n\nТекст"
        assert result["last_error"] is None
        assert dir_is_empty(tmp_path)
        doc_call = next(c for c in client.calls if c.schema is str)
        assert doc_call.tier == "pm"
        assert doc_call.max_tokens == make_config().LLM_FINAL_MAX_TOKENS

    async def test_ready_with_waiting_questions_ends_awaiting_user(self) -> None:
        client = make_client(synth=synthesis(ready=True, questions=["Ещё вопрос?"]))
        graph = build_graph(client, make_config())

        result = await graph.ainvoke(make_state())

        assert result["ready_for_docgen"] is True
        assert result["current_phase"] == "clarification"
        assert result["generated_docs"] == {}
        assert client.count("pm", str) == 0

    async def test_doc_gen_error_falls_back_to_knowledge_graph_document(self) -> None:
        client = make_client(
            synth=synthesis(ready=True, questions=[]),
            doc=RuntimeError("сбой генерации"),
        )
        graph = build_graph(client, make_config())

        result = await graph.ainvoke(make_state())

        assert result["current_phase"] == "completed"
        assert "сбой генерации" in result["last_error"]
        doc = result["generated_docs"]["PRD.md"]
        assert "Цели проекта" in doc
        assert "business_goals" in doc


class TestLimits:
    async def test_max_rounds_leads_to_timeout_and_docgen(self) -> None:
        client = make_client()
        graph = build_graph(client, make_config(MAX_ROUNDS=3))

        result = await graph.ainvoke(make_state(clarification_round=2))

        assert result["clarification_round"] == 3
        assert result["current_phase"] == "completed"
        assert "PRD.md" in result["generated_docs"]
        assert client.count("pm", str) == 1

    async def test_token_budget_exhausted_leads_to_timeout(self) -> None:
        client = make_client(tokens_per_call=100)
        graph = build_graph(client, make_config(TOKEN_BUDGET=500))

        result = await graph.ainvoke(make_state())

        # Сработал timeout, затем doc_gen: итоговая фаза completed
        assert result["current_phase"] == "completed"
        assert "PRD.md" in result["generated_docs"]
        assert client.count("pm", str) == 1

    async def test_budget_exhausted_at_round_start_skips_agents(self) -> None:
        client = make_client()
        graph = build_graph(client, make_config(TOKEN_BUDGET=500))

        result = await graph.ainvoke(
            make_state(
                total_tokens_used=500,
                clarification_round=1,
                last_error="Ошибка синтеза: сбой",
            )
        )

        assert client.count("agent", AgentOutput) == 0
        assert client.count("pm", SynthesisOutput) == 0
        assert client.count("pm", str) == 1
        assert result["current_phase"] == "completed"
        assert "PRD.md" in result["generated_docs"]
        assert result["clarification_round"] == 1
        assert result["last_error"] is None

    async def test_budget_not_exhausted_at_round_start_runs_normally(self) -> None:
        client = make_client()
        graph = build_graph(client, make_config(TOKEN_BUDGET=100_000))

        result = await graph.ainvoke(make_state(total_tokens_used=499))

        assert client.count("agent", AgentOutput) == 8
        assert client.count("pm", SynthesisOutput) == 1
        assert client.count("pm", str) == 0
        assert result["clarification_round"] == 1
        assert result["generated_docs"] == {}

    async def test_failed_agent_tokens_are_counted(self) -> None:
        client = make_client(agent=LLMTruncatedError("обрезан", tokens=70))
        graph = build_graph(client, make_config(DEBATE_ENABLED=False))

        result = await graph.ainvoke(make_state())

        reports: list[AgentReport] = result["analysis_reports"]
        assert [r.tokens for r in reports] == [70] * 4
        assert all(r.error and "LLMTruncatedError" in r.error for r in reports)
        assert result["total_tokens_used"] == 4 * 70

    async def test_failed_synthesis_tokens_are_counted(self) -> None:
        client = make_client(synth=LLMTruncatedError("обрезан", tokens=70))
        graph = build_graph(client, make_config(DEBATE_ENABLED=False))

        result = await graph.ainvoke(make_state())

        # 4 анализа по 100 токенов + сбойный синтез на 70
        assert result["total_tokens_used"] == 4 * 100 + 70
        assert "Ошибка синтеза" in result["last_error"]

    async def test_tokens_are_summed_and_added_to_input(self) -> None:
        client = make_client(tokens_per_call=100)
        graph = build_graph(client, make_config(DEBATE_ENABLED=True))

        result = await graph.ainvoke(make_state(total_tokens_used=50))

        # 4 анализа + 4 критики + синтез = 9 вызовов по 100 токенов
        assert result["total_tokens_used"] == 50 + 9 * 100


class TestRepeatedRun:
    async def test_second_run_resets_reports_and_keeps_knowledge(self) -> None:
        client = make_client(synth=synthesis(questions=["Кто пользователи?"]))
        graph = build_graph(client, make_config())

        first = await graph.ainvoke(make_state())
        second = await graph.ainvoke(first)

        assert len(second["analysis_reports"]) == 4
        assert len(second["critique_reports"]) == 4
        assert second["clarification_round"] == 2
        assert second["knowledge_graph"].business_goals.text == "Цели проекта"
        # Дубликат вопроса, ожидающего ответа, не добавляется повторно
        assert [q.id for q in second["open_questions"]] == [
            q.id for q in first["open_questions"]
        ]
        assert second["total_tokens_used"] == 2 * 900


class TestRouting:
    @pytest.mark.parametrize(
        ("debate", "expected"),
        [
            (True, [f"critique_{r.lower()}" for r in ROLES]),
            (False, "synthesize"),
        ],
    )
    def test_route_after_analysis(
        self, debate: bool, expected: list[str] | str
    ) -> None:
        state = make_state(
            analysis_reports=[
                AgentReport(role="PM", phase="analysis", output=agent_output("a"))
            ]
        )
        config = make_config(DEBATE_ENABLED=debate)
        assert route_after_analysis(state, config) == expected

    def test_route_at_round_start(self) -> None:
        config = make_config(TOKEN_BUDGET=1000)
        assert route_at_round_start(make_state(total_tokens_used=999), config) == [
            "analyze_pm",
            "analyze_architect",
            "analyze_ux",
            "analyze_qa",
        ]
        assert (
            route_at_round_start(make_state(total_tokens_used=1000), config)
            == "timeout"
        )

    def test_route_after_analysis_without_successful_reports_skips_critique(
        self,
    ) -> None:
        state = make_state(
            analysis_reports=[AgentReport(role="PM", phase="analysis", error="x")]
        )
        config = make_config(DEBATE_ENABLED=True)
        assert route_after_analysis(state, config) == "synthesize"

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            # last_error важнее всего остального
            (
                {
                    "last_error": "x",
                    "clarification_round": 99,
                    "ready_for_docgen": True,
                },
                "await_user",
            ),
            # лимит раундов важнее готовности
            ({"clarification_round": 5, "ready_for_docgen": True}, "timeout"),
            ({"total_tokens_used": 1000}, "timeout"),
            ({"total_tokens_used": 999, "ready_for_docgen": True}, "doc_gen"),
            ({"ready_for_docgen": False}, "await_user"),
        ],
    )
    def test_route_after_synthesis(self, fields: dict[str, Any], expected: str) -> None:
        config = make_config(MAX_ROUNDS=5, TOKEN_BUDGET=1000)
        assert route_after_synthesis(make_state(**fields), config) == expected

    def test_route_after_synthesis_waiting_question_blocks_docgen(self) -> None:
        question = OpenQuestion(id="Q-1", question="?", asked_by="PM")
        state = make_state(ready_for_docgen=True, open_questions=[question])
        assert route_after_synthesis(state, make_config()) == "await_user"

    def test_route_after_synthesis_answered_question_does_not_block(self) -> None:
        question = OpenQuestion(
            id="Q-1", question="?", asked_by="PM", status="answered", user_answer="да"
        )
        state = make_state(ready_for_docgen=True, open_questions=[question])
        assert route_after_synthesis(state, make_config()) == "doc_gen"
