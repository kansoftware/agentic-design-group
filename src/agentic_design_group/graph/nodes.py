"""Узлы графа раунда: агенты, синтез, тайм-аут и генерация документа."""

import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from agentic_design_group.agents.context import (
    Phase,
    build_agent_messages,
    build_docgen_messages,
    build_synthesis_messages,
)
from agentic_design_group.agents.llm import LLMClient, LLMOutputError
from agentic_design_group.core.config import AppConfig
from agentic_design_group.core.merge import (
    append_decisions,
    apply_knowledge_updates,
    merge_questions,
)
from agentic_design_group.core.schemas import AgentOutput, SynthesisOutput
from agentic_design_group.core.state import AgentReport, ProjectState
from agentic_design_group.core.types import AgentRole

logger = logging.getLogger(__name__)

NodeResult = dict[str, Any]


class Node(Protocol):
    """Асинхронный узел графа (протокол: LangGraph требует параметр ``state``)."""

    async def __call__(self, state: ProjectState) -> NodeResult:
        """Принимает состояние, возвращает частичное обновление."""
        ...


# Имя итогового документа в ``generated_docs``
DOC_NAME = "PRD.md"


@dataclass(frozen=True)
class Nodes:
    """Набор узлов графа, замкнутых на клиент LLM и конфигурацию."""

    start_round: Node
    analysis_done: Node
    make_agent_node: Callable[[AgentRole, Phase], Node]
    synthesize: Node
    timeout: Node
    doc_gen: Node


def _error_text(error: BaseException) -> str:
    """Непустое описание ошибки: тип исключения и сообщение."""
    return f"{type(error).__name__}: {error}"


def _error_tokens(error: BaseException) -> int:
    """Токены, потраченные на неудачный вызов (если ошибка их сообщает)."""
    return error.tokens if isinstance(error, LLMOutputError) else 0


def _select_reports(state: ProjectState, debate: bool) -> list[AgentReport]:
    """Выбирает успешные отчёты для синтеза.

    При включённых дебатах берутся отчёты критики; если ни одна критика не
    удалась, синтез использует отчёты анализа, чтобы не терять их.
    """
    if debate:
        critiques = [r for r in state.critique_reports if r.output is not None]
        if critiques:
            return critiques
    return [r for r in state.analysis_reports if r.output is not None]


def _fallback_document(state: ProjectState, error: str) -> str:
    """Документ на случай сбоя LLM: граф знаний в виде JSON."""
    graph_json = json.dumps(
        state.knowledge_graph.model_dump(mode="json"), ensure_ascii=False, indent=2
    )
    return (
        f"# Итоговое ТЗ\n\nОшибка генерации через LLM: {error}\n\n"
        f"Граф знаний проекта:\n\n```json\n{graph_json}\n```\n"
    )


def _make_agent_factory(
    client: LLMClient, config: AppConfig
) -> Callable[[AgentRole, Phase], Node]:
    """Фабрика узлов агентов для роли и фазы раунда."""

    def make_agent_node(role: AgentRole, phase: Phase) -> Node:
        async def agent_node(state: ProjectState) -> NodeResult:
            peers = state.analysis_reports if phase == "critique" else []
            try:
                messages = build_agent_messages(
                    state, role, phase, peers, config.HISTORY_MAX_MESSAGES
                )
                result = await client.structured("agent", AgentOutput, messages)
                report = AgentReport(
                    role=role, phase=phase, output=result.value, tokens=result.tokens
                )
            except Exception as e:  # noqa: BLE001 - сбой одного агента не валит раунд
                logger.warning(
                    "Агент %s (%s) завершился ошибкой", role, phase, exc_info=True
                )
                report = AgentReport(
                    role=role,
                    phase=phase,
                    error=_error_text(e),
                    tokens=_error_tokens(e),
                )
            return {f"{phase}_reports": [report], "total_tokens_used": report.tokens}

        return agent_node

    return make_agent_node


def _make_synthesize(client: LLMClient, config: AppConfig) -> Node:
    """Узел синтеза: объединяет отчёты агентов в обновления графа знаний."""

    async def synthesize(state: ProjectState) -> NodeResult:
        reports = _select_reports(state, config.DEBATE_ENABLED)
        if not reports:
            errors = "; ".join(
                f"{r.role} ({r.phase}): {r.error}"
                for r in [*state.analysis_reports, *state.critique_reports]
                if r.error
            )
            return {"last_error": f"Все агенты завершились с ошибкой: {errors}"}
        try:
            messages = build_synthesis_messages(
                state, reports, config.HISTORY_MAX_MESSAGES
            )
            result = await client.structured("pm", SynthesisOutput, messages)
        except Exception as e:  # noqa: BLE001 - раунд не засчитывается
            logger.warning("Синтез завершился ошибкой", exc_info=True)
            return {
                "last_error": f"Ошибка синтеза: {_error_text(e)}",
                "total_tokens_used": _error_tokens(e),
            }
        out = result.value
        return {
            "knowledge_graph": apply_knowledge_updates(
                state.knowledge_graph, out.knowledge_updates, "PM"
            ),
            "open_questions": merge_questions(
                state.open_questions,
                out.new_questions,
                "PM",
                lambda: uuid.uuid4().hex[:8],
            ),
            "decision_log": append_decisions(
                state.decision_log, out.decisions, datetime.now(UTC)
            ),
            "clarification_round": state.clarification_round + 1,
            "ready_for_docgen": out.ready_for_docgen,
            "total_tokens_used": result.tokens,
        }

    return synthesize


def _make_doc_gen(client: LLMClient, config: AppConfig) -> Node:
    """Узел генерации ТЗ: результат только в состоянии, на диск не пишет."""

    async def doc_gen(state: ProjectState) -> NodeResult:
        try:
            result = await client.text(
                "pm",
                build_docgen_messages(state),
                max_tokens=config.LLM_FINAL_MAX_TOKENS,
            )
        except Exception as e:  # noqa: BLE001 - вместо документа LLM даём заглушку
            logger.warning("Генерация документа завершилась ошибкой", exc_info=True)
            error = _error_text(e)
            return {
                "generated_docs": {DOC_NAME: _fallback_document(state, error)},
                "current_phase": "completed",
                "last_error": f"Ошибка генерации документа: {error}",
            }
        return {
            "generated_docs": {DOC_NAME: result.value},
            "current_phase": "completed",
            "total_tokens_used": result.tokens,
        }

    return doc_gen


def make_nodes(client: LLMClient, config: AppConfig) -> Nodes:
    """Создаёт узлы графа; глобального состояния нет."""

    async def start_round(state: ProjectState) -> NodeResult:
        """Сбрасывает данные предыдущего запуска (``None`` обнуляет отчёты)."""
        return {
            "analysis_reports": None,
            "critique_reports": None,
            "last_error": None,
            "ready_for_docgen": False,
            "current_phase": "clarification",
        }

    async def analysis_done(state: ProjectState) -> NodeResult:
        """Точка слияния параллельных агентов анализа (состояние не меняет)."""
        return {}

    async def timeout(state: ProjectState) -> NodeResult:
        """Помечает проект как достигший лимита; документ строит doc_gen."""
        return {"current_phase": "timeout"}

    return Nodes(
        start_round=start_round,
        analysis_done=analysis_done,
        make_agent_node=_make_agent_factory(client, config),
        synthesize=_make_synthesize(client, config),
        timeout=timeout,
        doc_gen=_make_doc_gen(client, config),
    )
