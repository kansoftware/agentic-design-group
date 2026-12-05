"""Чистые функции слияния результатов синтеза в состояние проекта."""

from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from agentic_design_group.core.schemas import (
    BlockName,
    DecisionDraft,
    KnowledgeGraphUpdate,
    QuestionDraft,
)
from agentic_design_group.core.state import (
    AgentRole,
    ContentBlock,
    DecisionLogEntry,
    KnowledgeGraph,
    OpenQuestion,
)

_BLOCK_NAMES: tuple[BlockName, ...] = (
    "business_goals",
    "user_stories",
    "technical_stack",
    "api_specifications",
    "non_functional_requirements",
    "security_requirements",
)


def apply_knowledge_updates(
    kg: KnowledgeGraph, update: KnowledgeGraphUpdate, editor: AgentRole
) -> KnowledgeGraph:
    """Возвращает новый граф: заменяются только блоки, не равные ``None``."""
    changes: dict[str, ContentBlock] = {}
    for name in _BLOCK_NAMES:
        draft = getattr(update, name)
        if draft is None:
            continue
        current: ContentBlock = getattr(kg, name)
        changes[name] = ContentBlock(
            text=draft.text,
            items=list(draft.items),
            status="discussed",
            last_edited_by=editor,
            version=current.version + 1,
        )
    return kg.model_copy(update=changes, deep=True)


def _normalize(text: str) -> str:
    return text.casefold().strip()


def merge_questions(
    existing: Sequence[OpenQuestion],
    drafts: Sequence[QuestionDraft],
    asked_by: AgentRole,
    new_id: Callable[[], str],
) -> list[OpenQuestion]:
    """Добавляет вопросы к существующим, пропуская дубликаты ожидающих ответа."""
    result = list(existing)
    seen = {_normalize(q.question) for q in existing if q.status == "waiting_user"}
    for draft in drafts:
        key = _normalize(draft.question)
        if key in seen:
            continue
        seen.add(key)
        result.append(
            OpenQuestion(
                id=f"Q-{new_id()}",
                question=draft.question,
                options=list(draft.options),
                asked_by=asked_by,
            )
        )
    return result


def append_decisions(
    log: Sequence[DecisionLogEntry],
    drafts: Sequence[DecisionDraft],
    now: datetime,
) -> list[DecisionLogEntry]:
    """Дополняет журнал решений; timestamp — ISO 8601 в UTC."""
    moment = now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)
    stamp = moment.isoformat()
    result = list(log)
    result.extend(
        DecisionLogEntry(
            timestamp=stamp,
            decision=draft.decision,
            reason=draft.reason,
            agreed_by=list(draft.agreed_by),
            dissented_by=list(draft.dissented_by),
        )
        for draft in drafts
    )
    return result
