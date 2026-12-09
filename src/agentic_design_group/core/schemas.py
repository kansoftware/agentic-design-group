"""Схемы структурированного вывода LLM.

Совместимы со strict JSON Schema: без ``dict[str, X]`` и словарей произвольной
формы. Идентификаторы, версии и временные метки назначает код, не LLM.
"""

from typing import Literal

from pydantic import BaseModel

from agentic_design_group.core.types import AgentRole

BlockName = Literal[
    "business_goals",
    "user_stories",
    "technical_stack",
    "api_specifications",
    "non_functional_requirements",
    "security_requirements",
]


class BlockDraft(BaseModel):
    """Черновик содержимого блока документации."""

    text: str
    items: list[str]


class KnowledgeGraphUpdate(BaseModel):
    """Предлагаемые изменения графа знаний; ``None`` — блок не меняется."""

    business_goals: BlockDraft | None = None
    user_stories: BlockDraft | None = None
    technical_stack: BlockDraft | None = None
    api_specifications: BlockDraft | None = None
    non_functional_requirements: BlockDraft | None = None
    security_requirements: BlockDraft | None = None


class QuestionDraft(BaseModel):
    """Черновик вопроса пользователю (ID назначает код)."""

    question: str
    options: list[str]


class DecisionDraft(BaseModel):
    """Черновик решения для журнала (timestamp назначает код)."""

    decision: str
    reason: str
    agreed_by: list[AgentRole]
    dissented_by: list[AgentRole]


class AgentOutput(BaseModel):
    """Структурированный вывод агента (роль известна коду, не LLM)."""

    analysis: str
    knowledge_updates: KnowledgeGraphUpdate
    new_questions: list[QuestionDraft]
    concerns: list[str]


class SynthesisOutput(BaseModel):
    """Структурированный вывод узла синтеза."""

    knowledge_updates: KnowledgeGraphUpdate
    new_questions: list[QuestionDraft]
    decisions: list[DecisionDraft]
    ready_for_docgen: bool
    summary: str


__all__ = [
    "AgentOutput",
    "AgentRole",
    "BlockDraft",
    "BlockName",
    "DecisionDraft",
    "KnowledgeGraphUpdate",
    "QuestionDraft",
    "SynthesisOutput",
]
