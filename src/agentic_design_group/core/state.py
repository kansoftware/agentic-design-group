from typing import Annotated, Literal

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


def replace_list(left: list, right: list) -> list:
    """Редьюсер для замены списка (если пришел не пустой) или конкатенации."""
    # Если right - это именно список с элементами, мы можем решить, заменять или добавлять.
    # Но в LangGraph для "сброса" нам нужно, чтобы узел мог вернуть что-то, что затрет старое.
    # По умолчанию мы будем объединять, но если пришел специальный сигнал или пустой список от узла синтеза - 
    # подождите, стандартный паттерн для сброса - это либо возвращать новое состояние целиком (если не используется Annotated),
    # либо иметь редьюсер, который умеет обрабатывать 'None' или специфические флаги.
    
    # Упростим: если пришедший список начинается с None (условный хак) или мы просто хотим заменять 
    # всё, что пришло от параллельных узлов.
    # На самом деле, для agent_outputs нам нужно накопление от параллельных узлов, 
    # но ПОСЛЕ синтеза нам нужно его очистить.
    
    # Правильный подход для LangGraph: 
    # Если мы хотим накопления - оставляем add. 
    # Если хотим очистки - узел синтеза должен иметь доступ к удалению.
    # Но в LangGraph редьюсер `add` всегда добавляет.
    
    # Используем логику: если в right пришел пустой список, и это вызов от узла синтеза (который хочет сбросить),
    # то это не сработает с `add`.
    
    # Давайте сделаем так: если right - это список, мы его возвращаем (заменяем). 
    # А для ПАРАЛЛЕЛЬНЫХ узлов мы будем возвращать по одному элементу, и нам нужно их копить.
    # Это противоречие. 
    
    # Решение: параллельные узлы возвращают [output], а узел синтеза возвращает []. 
    # Тогда редьюсер должен понимать: если пришло несколько списков в одной транзакции (fan-in), их надо сложить.
    # Если пришел один пустой список - возможно это сброс.
    
    # На самом деле, самый надежный способ сброса в LangGraph с редьюсерами - 
    # это возвращать весь стейт без Annotated поля, но это некрасиво.
    
    # Сделаем редьюсер, который объединяет, но если пришло ПУСТОЕ значение (специальный маркер), то сбрасывает.
    if right is None:
        return []
    return left + right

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
    items: list[dict | str] = Field(default_factory=list) # Для списков (user stories, endpoints)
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
    agent_outputs: Annotated[list[AgentOutput], replace_list] = Field(default_factory=list)
    # История сообщений для LangChain
    messages: Annotated[list, add_messages] = Field(default_factory=list)
    
    # Метрики и результаты
    total_tokens_used: int = 0
    TOKEN_BUDGET: int = Field(default=500_000, frozen=True)
    generated_docs: dict[str, str] = Field(default_factory=dict) # Имя файла -> Markdown контент
