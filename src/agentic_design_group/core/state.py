"""Модели состояния проекта для LangGraph и снапшотов в БД."""

import json
import operator
from typing import Annotated, Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentic_design_group.core.schemas import AgentOutput
from agentic_design_group.core.types import AgentRole

T = TypeVar("T")

BlockStatus = Literal["draft", "discussed", "confirmed", "rejected"]
# "drafting" оставлен для совместимости со старыми снапшотами
ProjectPhase = Literal["clarification", "drafting", "completed", "timeout"]


def reset_or_extend(left: list[T], right: list[T] | None) -> list[T]:
    """Редьюсер: ``None`` сбрасывает список, иначе значения добавляются."""
    if right is None:
        return []
    return [*left, *right]


class ContentBlock(BaseModel):
    """Блок контента документации."""

    text: str = ""
    items: list[str] = Field(default_factory=list)
    status: BlockStatus = "draft"
    last_edited_by: AgentRole | None = None
    version: int = 1

    @field_validator("items", mode="before")
    @classmethod
    def _stringify_items(cls, value: Any) -> Any:
        """Преобразует словари из старых снапшотов в JSON-строки."""
        if isinstance(value, list):
            return [
                json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else item
                for item in value
            ]
        return value


class OpenQuestion(BaseModel):
    """Открытый вопрос к пользователю."""

    id: str  # Q-{id}
    question: str
    options: list[str] = Field(default_factory=list)
    asked_by: AgentRole
    status: Literal["waiting_user", "answered", "skipped"] = "waiting_user"
    user_answer: str | None = None


class DecisionLogEntry(BaseModel):
    """Запись в журнале принятых решений."""

    timestamp: str  # ISO 8601
    decision: str
    reason: str
    agreed_by: list[AgentRole]
    dissented_by: list[AgentRole] = Field(default_factory=list)


class UserInput(BaseModel):
    """Реплика пользователя в конкретном раунде."""

    round: int
    text: str


class AgentReport(BaseModel):
    """Отчёт одного агента за фазу раунда."""

    role: AgentRole
    phase: Literal["analysis", "critique"]
    output: AgentOutput | None = None
    error: str | None = None
    tokens: int = 0


class KnowledgeGraph(BaseModel):
    """Граф знаний проекта (структурированная документация)."""

    business_goals: ContentBlock = Field(default_factory=ContentBlock)
    user_stories: ContentBlock = Field(default_factory=ContentBlock)
    technical_stack: ContentBlock = Field(default_factory=ContentBlock)
    api_specifications: ContentBlock = Field(default_factory=ContentBlock)
    non_functional_requirements: ContentBlock = Field(default_factory=ContentBlock)
    security_requirements: ContentBlock = Field(default_factory=ContentBlock)


class ProjectState(BaseModel):
    """Глобальное состояние проекта в LangGraph."""

    # Лишние поля старых снапшотов (messages, TOKEN_BUDGET и т.п.) игнорируются
    model_config = ConfigDict(extra="ignore")

    project_id: str
    title: str
    version: str = "0.1.0"
    current_phase: ProjectPhase = "clarification"
    clarification_round: int = 0

    knowledge_graph: KnowledgeGraph = Field(default_factory=KnowledgeGraph)
    open_questions: list[OpenQuestion] = Field(default_factory=list)
    decision_log: list[DecisionLogEntry] = Field(default_factory=list)
    user_inputs: list[UserInput] = Field(default_factory=list)

    # Накопление от параллельных узлов; None сбрасывает список
    analysis_reports: Annotated[list[AgentReport], reset_or_extend] = Field(
        default_factory=list
    )
    critique_reports: Annotated[list[AgentReport], reset_or_extend] = Field(
        default_factory=list
    )

    total_tokens_used: Annotated[int, operator.add] = 0
    last_error: str | None = None
    ready_for_docgen: bool = False
    generated_docs: dict[str, str] = Field(default_factory=dict)  # файл -> Markdown


__all__ = [
    "AgentReport",
    "AgentRole",
    "BlockStatus",
    "ContentBlock",
    "DecisionLogEntry",
    "KnowledgeGraph",
    "OpenQuestion",
    "ProjectPhase",
    "ProjectState",
    "UserInput",
    "reset_or_extend",
]
