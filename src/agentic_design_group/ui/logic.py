"""Чистая логика UI: ответы на вопросы, подготовка входа раунда, запуск графа.

Модуль не зависит от Streamlit, поэтому полностью покрывается тестами.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langgraph.graph.state import CompiledStateGraph

from agentic_design_group.agents.llm import LLMClient
from agentic_design_group.core.state import OpenQuestion, ProjectState, UserInput

# Вариант radio, при выборе которого используется текст из поля ввода
CUSTOM_OPTION = "Свой вариант"

# Тип скомпилированного графа раунда
RoundGraph = CompiledStateGraph[ProjectState, Any, Any, Any]

# Подписи блоков графа знаний (порядок совпадает с KnowledgeGraph)
BLOCK_LABELS: dict[str, str] = {
    "business_goals": "Бизнес-цели",
    "user_stories": "Пользовательские истории",
    "technical_stack": "Технический стек",
    "api_specifications": "Спецификации API",
    "non_functional_requirements": "Нефункциональные требования",
    "security_requirements": "Требования безопасности",
}

# Подписи узлов графа для строки статуса
_NODE_LABELS: dict[str, str] = {
    "start_round": "Раунд запущен",
    "analysis_done": "Фаза анализа завершена",
    "synthesize": "Синтез результатов (PM)",
    "timeout": "Достигнут лимит раундов",
    "doc_gen": "Генерация итогового ТЗ",
}
_ROLE_LABELS: dict[str, str] = {
    "pm": "PM",
    "architect": "Архитектор",
    "ux": "UX",
    "qa": "QA",
}


@dataclass(frozen=True)
class Answer:
    """Ответ пользователя на открытый вопрос."""

    question_id: str
    text: str
    skipped: bool


def collect_answer(
    question: OpenQuestion,
    choice: str | None,
    custom_text: str,
    skipped: bool,
) -> Answer:
    """Собирает ответ на вопрос из значений виджетов.

    ``choice`` - выбранный пункт radio (``None``, если ничего не выбрано).
    Текст из поля ввода учитывается только при выборе «Свой вариант» или если
    у вопроса нет заготовленных вариантов; иначе он игнорируется.
    Пропуск имеет приоритет над любым введённым ответом.
    """
    if skipped:
        return Answer(question.id, "", True)
    use_custom = choice == CUSTOM_OPTION or not question.options
    if use_custom:
        text = custom_text.strip()
    else:
        text = (choice or "").strip()
    return Answer(question.id, text, False)


def _has_content(answer: Answer) -> bool:
    """Ответ что-то меняет: непустой текст или пропуск."""
    return answer.skipped or bool(answer.text.strip())


def apply_answers(state: ProjectState, answers: Sequence[Answer]) -> ProjectState:
    """Применяет ответы к вопросам в ожидании; исходное состояние не меняется.

    Непустой ответ -> ``answered`` + ``user_answer``; пропуск -> ``skipped``;
    вопросы без ответа остаются ``waiting_user``.
    """
    result = state.model_copy(deep=True)
    by_id = {a.question_id: a for a in answers}
    for question in result.open_questions:
        answer = by_id.get(question.id)
        if answer is None or question.status != "waiting_user":
            continue
        if answer.skipped:
            question.status = "skipped"
        elif answer.text.strip():
            question.status = "answered"
            question.user_answer = answer.text.strip()
    return result


def prepare_round_input(
    state: ProjectState, comment: str, answers: Sequence[Answer]
) -> ProjectState:
    """Готовит вход раунда: применяет ответы и добавляет реплику пользователя."""
    result = apply_answers(state, answers)
    text = comment.strip()
    if text:
        result.user_inputs.append(UserInput(round=state.clarification_round, text=text))
    return result


def can_start_round(
    state: ProjectState, comment: str, answers: Sequence[Answer]
) -> bool:
    """Можно ли запускать раунд с введёнными данными.

    Завершённый проект не обсуждается. Если последний раунд завершился
    ошибкой, новый ввод запрещён: ввод уже сохранён в состоянии, доступен
    только повтор раунда (иначе реплика пользователя продублировалась бы).
    Первый раунд требует комментария (описания идеи); далее достаточно
    комментария, ответа или пропуска.
    """
    if state.current_phase == "completed" or state.last_error:
        return False
    has_comment = bool(comment.strip())
    if state.clarification_round == 0:
        return has_comment
    return has_comment or any(_has_content(a) for a in answers)


def describe_node(name: str) -> str:
    """Человекочитаемая подпись узла графа для строки статуса."""
    if name in _NODE_LABELS:
        return _NODE_LABELS[name]
    for prefix, label in (("analyze_", "Анализ"), ("critique_", "Критика")):
        if name.startswith(prefix):
            role = name.removeprefix(prefix)
            return f"{label}: {_ROLE_LABELS.get(role, role)}"
    return name


def budget_fraction(used: int, budget: int) -> float:
    """Доля израсходованного бюджета токенов в диапазоне 0..1."""
    if budget <= 0:
        return 1.0
    return min(max(used / budget, 0.0), 1.0)


async def run_round(
    graph: RoundGraph,
    state: ProjectState,
    on_status: Callable[[str], None] | None = None,
    client: LLMClient | None = None,
) -> ProjectState:
    """Выполняет один раунд и возвращает итоговое состояние.

    Режим ``updates`` сообщает имена завершённых узлов (в ``on_status``),
    режим ``values`` - полное состояние; берётся последнее.
    Если передан ``client``, его ресурсы текущего цикла событий освобождаются
    в ``finally`` (внутри того же ``asyncio.run``, что и сам раунд).
    """
    final: Any = None
    try:
        async for mode, data in graph.astream(state, stream_mode=["updates", "values"]):
            if mode == "updates":
                if on_status is None:
                    continue
                for node_name in data:
                    if not node_name.startswith("__"):
                        on_status(node_name)
            elif mode == "values":
                final = data
    finally:
        if client is not None:
            await client.aclose()
    if final is None:
        raise RuntimeError("Граф не вернул состояние раунда")
    return ProjectState.model_validate(final)
