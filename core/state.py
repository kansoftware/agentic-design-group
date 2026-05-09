from typing import Annotated, Literal
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages

# --- Атомарные типы данных ---

# Статусы блоков документации
BlockStatus = Literal["draft", "discussed", "confirmed", "rejected"]
# Фазы проекта
ProjectPhase = Literal["clarification", "drafting", "completed", "timeout"]
# Роли агентов
AgentRole = Literal["PM", "ARCHITECT", "UX", "QA"]

class ContentBlock(BaseModel):
    """Базовый блок контента документации."""
    text: str = ""
    items: list[dict] = Field(default_factory=list) # Для списков (user stories, endpoints)
    status: BlockStatus = "draft"
    last_edited_by: AgentRole | None = None
    version: int = 1

class OpenQuestion(BaseModel):
    """Открытый вопрос к пользователю."""
    id: str # Q-{uuid}
    question: str
    options: list[str] = Field(default_factory=list) # Варианты ответов
    asked_by: AgentRole
    status: Literal["waiting_user", "answered", "skipped"] = "waiting_user"
    user_answer: str | None = None

class DecisionLogEntry(BaseModel):
    """Запись в логе принятых решений."""
    timestamp: str # ISO 8601
    decision: str
    reason: str
    agreed_by: list[AgentRole]
    dissented_by: list[AgentRole] = Field(default_factory=list)

class AgentOutput(BaseModel):
    """Структурированный вывод агента для узла синтеза."""
    role: AgentRole
    analysis: str
    proposed_knowledge_updates: dict[str, ContentBlock] # Ключ = имя блока (например, 'user_stories')
    new_questions: list[OpenQuestion]
    concerns: list[str] # Критические замечания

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
    project_id: str
    title: str
    version: str = "0.1.0"
    current_phase: ProjectPhase = "clarification"
    
    # Счетчики итераций
    clarification_round: int = 0
    MAX_CLARIFICATION_ROUNDS: int = Field(default=5, frozen=True)
    
    # Основные данные
    knowledge_graph: KnowledgeGraph = Field(default_factory=KnowledgeGraph)
    open_questions: list[OpenQuestion] = Field(default_factory=list)
    decision_log: list[DecisionLogEntry] = Field(default_factory=list)
    
    # Буферы для работы графа
    agent_outputs: list[AgentOutput] = Field(default_factory=list)
    # История сообщений для LangChain
    messages: Annotated[list, add_messages] = Field(default_factory=list)
    
    # Метрики и результаты
    total_tokens_used: int = 0
    TOKEN_BUDGET: int = Field(default=500_000, frozen=True)
    generated_docs: dict[str, str] = Field(default_factory=dict) # Имя файла -> Markdown контент
