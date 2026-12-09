"""Тесты построения контекста и промптов агентов."""

import json

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from agentic_design_group.agents import prompts
from agentic_design_group.agents.context import (
    Phase,
    build_agent_messages,
    build_docgen_messages,
    build_synthesis_messages,
    project_snapshot_json,
)
from agentic_design_group.agents.prompts import ROLE_PROMPTS
from agentic_design_group.core.schemas import (
    AgentOutput,
    BlockDraft,
    KnowledgeGraphUpdate,
)
from agentic_design_group.core.state import (
    AgentReport,
    ContentBlock,
    DecisionLogEntry,
    KnowledgeGraph,
    OpenQuestion,
    ProjectState,
    UserInput,
)
from agentic_design_group.core.types import AgentRole

ROLES: list[AgentRole] = ["PM", "ARCHITECT", "UX", "QA"]


def _text(messages: list[BaseMessage]) -> str:
    """Склеивает текст всех сообщений."""
    return "\n".join(str(m.content) for m in messages)


def _report(
    role: AgentRole,
    phase: Phase = "analysis",
    *,
    error: bool = False,
) -> AgentReport:
    """Создаёт отчёт с уникальным маркером анализа ``анализ-<роль>``."""
    output = None
    if not error:
        output = AgentOutput(
            analysis=f"анализ-{role}",
            knowledge_updates=KnowledgeGraphUpdate(
                business_goals=BlockDraft(text=f"цель-{role}", items=[])
            ),
            new_questions=[],
            concerns=[f"риск-{role}"],
        )
    return AgentReport(
        role=role,
        phase=phase,
        output=output,
        error="сбой-LLM" if error else None,
    )


@pytest.fixture
def state() -> ProjectState:
    return ProjectState(
        project_id="p1",
        title="Проект",
        knowledge_graph=KnowledgeGraph(
            business_goals=ContentBlock(text="Цель-проекта", status="confirmed")
        ),
        open_questions=[
            OpenQuestion(
                id="Q-1",
                question="Какая платформа?",
                options=["web", "mobile"],
                asked_by="PM",
                status="answered",
                user_answer="ответ-пользователя-web",
            ),
            OpenQuestion(
                id="Q-2",
                question="Нужен ли офлайн?",
                asked_by="UX",
            ),
        ],
        user_inputs=[UserInput(round=i, text=f"реплика-{i}") for i in range(1, 6)],
        generated_docs={"tz.md": "СЕКРЕТНЫЙ-ДОКУМЕНТ"},
        analysis_reports=[_report("PM")],
    )


class TestSnapshot:
    def test_contains_required_keys(self, state: ProjectState) -> None:
        data = json.loads(project_snapshot_json(state))
        assert set(data) == {"knowledge_graph", "open_questions", "decision_log"}

    def test_user_answer_in_snapshot(self, state: ProjectState) -> None:
        snapshot = project_snapshot_json(state)
        assert "ответ-пользователя-web" in snapshot
        assert "Q-2" in snapshot  # неотвеченные вопросы тоже присутствуют

    def test_excludes_docs_reports_and_inputs(self, state: ProjectState) -> None:
        snapshot = project_snapshot_json(state)
        assert "СЕКРЕТНЫЙ-ДОКУМЕНТ" not in snapshot
        assert "анализ-PM" not in snapshot
        assert "реплика-1" not in snapshot

    def test_decision_log_truncated_to_last_20(self) -> None:
        decisions = [
            DecisionLogEntry(
                timestamp="2026-01-01T00:00:00Z",
                decision=f"решение-{i:02d}",
                reason="причина",
                agreed_by=["PM"],
            )
            for i in range(25)
        ]
        state = ProjectState(project_id="p", title="t", decision_log=decisions)
        data = json.loads(project_snapshot_json(state))
        assert len(data["decision_log"]) == 20
        assert data["decision_log"][0]["decision"] == "решение-05"
        assert data["decision_log"][-1]["decision"] == "решение-24"

    def test_cyrillic_not_escaped(self, state: ProjectState) -> None:
        assert "Какая платформа?" in project_snapshot_json(state)


class TestAgentMessages:
    def test_starts_with_system_message(self, state: ProjectState) -> None:
        messages = build_agent_messages(state, "PM", "analysis", [], 10)
        assert isinstance(messages[0], SystemMessage)
        assert str(messages[0].content).startswith(ROLE_PROMPTS["PM"])
        assert "Цель-проекта" in str(messages[0].content)
        assert isinstance(messages[-1], HumanMessage)

    def test_analysis_has_no_peer_reports(self, state: ProjectState) -> None:
        peers = [_report(r) for r in ROLES]
        text = _text(build_agent_messages(state, "PM", "analysis", peers, 10))
        for role in ROLES:
            assert f"анализ-{role}" not in text
        assert prompts.ANALYSIS_TASK in text

    def test_critique_has_other_roles_only(self, state: ProjectState) -> None:
        peers = [_report(r, "analysis") for r in ROLES]  # включая собственный
        text = _text(build_agent_messages(state, "PM", "critique", peers, 10))
        for role in ("ARCHITECT", "UX", "QA"):
            assert f"анализ-{role}" in text
        assert "анализ-PM" not in text
        assert prompts.CRITIQUE_TASK in text

    def test_critique_skips_errored_reports(self, state: ProjectState) -> None:
        peers = [
            _report("ARCHITECT"),
            _report("UX", error=True),
            _report("QA"),
        ]
        text = _text(build_agent_messages(state, "PM", "critique", peers, 10))
        assert "анализ-ARCHITECT" in text
        assert "анализ-QA" in text
        assert "сбой-LLM" not in text
        assert '"role": "UX"' not in text

    def test_critique_report_serialization(self, state: ProjectState) -> None:
        messages = build_agent_messages(state, "PM", "critique", [_report("QA")], 10)
        content = str(messages[-1].content)
        start = content.index("[")
        data = json.loads(content[start:])
        assert len(data) == 1
        assert set(data[0]) == {
            "role",
            "analysis",
            "knowledge_updates",
            "new_questions",
            "concerns",
        }
        assert data[0]["role"] == "QA"
        assert data[0]["concerns"] == ["риск-QA"]

    def test_history_truncated_to_limit(self, state: ProjectState) -> None:
        messages = build_agent_messages(state, "QA", "analysis", [], 2)
        history = [m for m in messages[1:-1] if isinstance(m, HumanMessage)]
        assert [str(m.content) for m in history] == [
            "[Раунд 4] реплика-4",
            "[Раунд 5] реплика-5",
        ]
        assert "реплика-3" not in _text(messages)

    def test_history_limit_zero(self, state: ProjectState) -> None:
        messages = build_agent_messages(state, "QA", "analysis", [], 0)
        assert "реплика-5" not in _text(messages)
        assert len(messages) == 2  # система + задание

    def test_generated_docs_not_in_prompt(self, state: ProjectState) -> None:
        phases: list[Phase] = ["analysis", "critique"]
        for phase in phases:
            peers = [_report("PM")]
            text = _text(build_agent_messages(state, "UX", phase, peers, 10))
            assert "СЕКРЕТНЫЙ-ДОКУМЕНТ" not in text

    def test_answer_in_agent_prompt(self, state: ProjectState) -> None:
        text = _text(build_agent_messages(state, "UX", "analysis", [], 10))
        assert "ответ-пользователя-web" in text


class TestSynthesisMessages:
    def test_contains_reports_snapshot_and_inputs(self, state: ProjectState) -> None:
        reports = [_report(r, "critique") for r in ROLES]
        messages = build_synthesis_messages(state, reports)
        assert isinstance(messages[0], SystemMessage)
        system = str(messages[0].content)
        assert system.startswith(prompts.SYNTHESIS_PROMPT)
        assert "Цель-проекта" in system
        text = _text(messages)
        for role in ROLES:
            assert f"анализ-{role}" in text
        assert "реплика-5" in text
        assert "СЕКРЕТНЫЙ-ДОКУМЕНТ" not in text

    def test_skips_errored_reports(self, state: ProjectState) -> None:
        reports = [_report("PM"), _report("QA", error=True)]
        text = _text(build_synthesis_messages(state, reports))
        assert "анализ-PM" in text
        assert "сбой-LLM" not in text


class TestDocgenMessages:
    def test_contains_graph_and_decisions_without_reports(
        self, state: ProjectState
    ) -> None:
        state.decision_log.append(
            DecisionLogEntry(
                timestamp="2026-01-01T00:00:00Z",
                decision="решение-docgen",
                reason="причина",
                agreed_by=["PM"],
            )
        )
        messages = build_docgen_messages(state)
        text = _text(messages)
        assert prompts.DOC_GEN_PROMPT in text
        assert "Цель-проекта" in text
        assert "решение-docgen" in text
        assert "анализ-PM" not in text
        assert "СЕКРЕТНЫЙ-ДОКУМЕНТ" not in text


class TestPrompts:
    def test_role_prompts_cover_all_roles(self) -> None:
        assert set(ROLE_PROMPTS) == set(ROLES)
        assert all(ROLE_PROMPTS[r].strip() for r in ROLES)

    def test_removed_json_schema_artifacts(self) -> None:
        for name in ("AGENT_OUTPUT_SCHEMA", "SYNTHESIS_SCHEMA", "FIX_JSON_PROMPT"):
            assert not hasattr(prompts, name)

    @pytest.mark.parametrize(
        "name",
        ["ANALYSIS_TASK", "CRITIQUE_TASK", "SYNTHESIS_PROMPT", "DOC_GEN_PROMPT"],
    )
    def test_no_format_leftovers(self, name: str) -> None:
        text = getattr(prompts, name)
        assert "{" not in text and "}" not in text
        assert "{role}" not in text

    def test_role_prompts_have_no_format_leftovers(self) -> None:
        for text in ROLE_PROMPTS.values():
            assert "{" not in text and "}" not in text

    def test_synthesis_prompt_states_docgen_condition(self) -> None:
        assert "ready_for_docgen" in prompts.SYNTHESIS_PROMPT

    @pytest.mark.parametrize(
        "name",
        ["ANALYSIS_TASK", "CRITIQUE_TASK", "SYNTHESIS_PROMPT", "DOC_GEN_PROMPT"],
    )
    def test_no_reasoning_output_request(self, name: str) -> None:
        # Просьба вывести рассуждения в <think> вызывает content_filter у Claude
        text = getattr(prompts, name)
        assert "<think>" not in text
        assert "рассуждени" not in text.lower()
