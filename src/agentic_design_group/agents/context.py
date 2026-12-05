"""Построение сообщений для LLM: агенты, синтез и генерация документов."""

import json
from typing import Any, Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from agentic_design_group.agents.prompts import (
    ANALYSIS_TASK,
    CRITIQUE_TASK,
    DOC_GEN_PROMPT,
    ROLE_PROMPTS,
    SYNTHESIS_PROMPT,
)
from agentic_design_group.core.state import AgentReport, ProjectState, UserInput
from agentic_design_group.core.types import AgentRole

Phase = Literal["analysis", "critique"]

# Сколько последних записей журнала решений попадает в снапшот
DECISION_LOG_LIMIT = 20
# Сколько последних реплик пользователя видит синтез по умолчанию
SYNTHESIS_HISTORY_LIMIT = 10


def _dumps(data: Any) -> str:
    """Сериализует данные в читаемый JSON без экранирования кириллицы."""
    return json.dumps(data, ensure_ascii=False, indent=2)


def project_snapshot_json(state: ProjectState) -> str:
    """Возвращает JSON-снапшот состояния проекта для промпта.

    Включает граф знаний, все вопросы (с ответами пользователя) и последние
    записи журнала решений. Документы, отчёты агентов и реплики пользователя
    не включаются.
    """
    snapshot = {
        "knowledge_graph": state.knowledge_graph.model_dump(mode="json"),
        "open_questions": [q.model_dump(mode="json") for q in state.open_questions],
        "decision_log": [
            d.model_dump(mode="json") for d in state.decision_log[-DECISION_LOG_LIMIT:]
        ],
    }
    return _dumps(snapshot)


def _reports_json(reports: list[AgentReport]) -> str:
    """Сериализует отчёты (без ошибочных) в JSON-список."""
    items = [
        {
            "role": r.role,
            "analysis": r.output.analysis,
            "knowledge_updates": r.output.knowledge_updates.model_dump(
                mode="json", exclude_none=True
            ),
            "new_questions": [
                q.model_dump(mode="json") for q in r.output.new_questions
            ],
            "concerns": r.output.concerns,
        }
        for r in reports
        if r.output is not None
    ]
    return _dumps(items)


def _history_messages(inputs: list[UserInput], limit: int) -> list[BaseMessage]:
    """Превращает последние ``limit`` реплик пользователя в HumanMessage."""
    if limit <= 0:
        return []
    return [
        HumanMessage(content=f"[Раунд {item.round}] {item.text}")
        for item in inputs[-limit:]
    ]


def build_agent_messages(
    state: ProjectState,
    role: AgentRole,
    phase: Phase,
    peer_reports: list[AgentReport],
    history_limit: int,
) -> list[BaseMessage]:
    """Собирает сообщения для агента на заданной фазе раунда.

    В фазе анализа отчёты коллег не показываются. В фазе критики показываются
    только успешные отчёты других ролей.
    """
    system = SystemMessage(
        content=(
            f"{ROLE_PROMPTS[role]}\nТЕКУЩЕЕ СОСТОЯНИЕ ПРОЕКТА:\n"
            f"{project_snapshot_json(state)}\n"
        )
    )
    if phase == "critique":
        peers = [r for r in peer_reports if r.role != role]
        task = f"{CRITIQUE_TASK}{_reports_json(peers)}"
    else:
        task = ANALYSIS_TASK
    return [
        system,
        *_history_messages(state.user_inputs, history_limit),
        HumanMessage(content=task),
    ]


def build_synthesis_messages(
    state: ProjectState,
    reports: list[AgentReport],
    history_limit: int = SYNTHESIS_HISTORY_LIMIT,
) -> list[BaseMessage]:
    """Собирает сообщения для узла синтеза."""
    system = SystemMessage(
        content=(
            f"{SYNTHESIS_PROMPT}\nТЕКУЩЕЕ СОСТОЯНИЕ ПРОЕКТА:\n"
            f"{project_snapshot_json(state)}\n"
        )
    )
    return [
        system,
        *_history_messages(state.user_inputs, history_limit),
        HumanMessage(content=f"ОТЧЁТЫ АГЕНТОВ:\n{_reports_json(reports)}"),
    ]


def build_docgen_messages(state: ProjectState) -> list[BaseMessage]:
    """Собирает сообщения для генерации финального ТЗ."""
    context = {
        "knowledge_graph": state.knowledge_graph.model_dump(mode="json"),
        "decision_log": [d.model_dump(mode="json") for d in state.decision_log],
    }
    return [
        SystemMessage(
            content=f"{DOC_GEN_PROMPT}\nГРАФ ЗНАНИЙ И РЕШЕНИЯ ПРОЕКТА:\n{_dumps(context)}\n"
        ),
        HumanMessage(content="Сгенерируй финальное ТЗ."),
    ]
