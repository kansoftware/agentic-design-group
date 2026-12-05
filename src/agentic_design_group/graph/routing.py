"""Маршрутизация графа: решения после анализа и после синтеза."""

from typing import Literal

from agentic_design_group.core.config import AppConfig
from agentic_design_group.core.state import ProjectState
from agentic_design_group.core.types import AgentRole

ROLES: tuple[AgentRole, ...] = ("PM", "ARCHITECT", "UX", "QA")


def analysis_node_name(role: AgentRole) -> str:
    """Имя узла анализа для роли."""
    return f"analyze_{role.lower()}"


def critique_node_name(role: AgentRole) -> str:
    """Имя узла критики для роли."""
    return f"critique_{role.lower()}"


def route_at_round_start(
    state: ProjectState, config: AppConfig
) -> list[str] | Literal["timeout"]:
    """Решает, запускать ли раунд или сразу завершать проект.

    Если бюджет токенов исчерпан уже к началу раунда (например, из-за
    повторов раунда с падающим синтезом), агенты не запускаются: граф идёт
    в ``timeout`` -> ``doc_gen`` и формирует документ из имеющихся знаний.
    Иначе запускаются все четыре агента анализа.
    """
    if state.total_tokens_used >= config.TOKEN_BUDGET:
        return "timeout"
    return [analysis_node_name(role) for role in ROLES]


def route_after_analysis(
    state: ProjectState, config: AppConfig
) -> list[str] | Literal["synthesize"]:
    """Решает, запускать ли фазу критики.

    Критика запускается только при включённых дебатах и если хотя бы один агент
    успешно завершил анализ: без отчётов критиковать нечего.
    """
    has_output = any(r.output is not None for r in state.analysis_reports)
    if config.DEBATE_ENABLED and has_output:
        return [critique_node_name(role) for role in ROLES]
    return "synthesize"


def route_after_synthesis(
    state: ProjectState, config: AppConfig
) -> Literal["doc_gen", "timeout", "await_user"]:
    """Решает, что делать после синтеза.

    Бюджет токенов проверяется также в начале раунда (``route_at_round_start``):
    иначе повторы раунда после сбоя синтеза тратили бы токены без ограничений.

    Порядок проверок важен:
    1. Ошибка синтеза -> раунд не засчитан, ждём пользователя (повтор запуска).
    2. Исчерпан бюджет токенов или лимит раундов -> ``timeout``. Проверка идёт
       после синтеза, который уже увеличил ``clarification_round``, поэтому при
       ``MAX_ROUNDS = N`` последний допустимый раунд - N-й, и по его итогам
       документ формируется принудительно.
    3. Синтез готов, а вопросов без ответа нет -> ``doc_gen``.
    4. Иначе ждём ответов пользователя (``"await_user"`` соответствует ``END``).
    """
    if state.last_error:
        return "await_user"
    if (
        state.total_tokens_used >= config.TOKEN_BUDGET
        or state.clarification_round >= config.MAX_ROUNDS
    ):
        return "timeout"
    has_waiting = any(q.status == "waiting_user" for q in state.open_questions)
    if state.ready_for_docgen and not has_waiting:
        return "doc_gen"
    return "await_user"
