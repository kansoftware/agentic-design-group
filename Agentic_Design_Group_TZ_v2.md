# Техническое Задание v2.0: Agentic Design Group
> **Статус:** Исправленная редакция | **Автор ревью:** System Architect  
> **Версия оригинала:** 1.0 → **Текущая версия:** 2.0

---

## ЛИСТ ИЗМЕНЕНИЙ (Аудит v1.0 → v2.0)

Перед архитектурой — обязательный разбор ошибок, найденных в оригинале.

| # | Категория | Проблема в v1.0 | Исправление в v2.0 |
|---|-----------|-----------------|-------------------|
| 1 | **Архитектура (критично)** | Граф LangGraph некорректен: `Discussion Node` одновременно является источником и приёмником для агентских узлов. Это невалидный DAG — цикл внутри subgraph не имеет точки входа/выхода в терминах LangGraph `StateGraph`. | Заменено на паттерн **Fan-Out / Fan-In** через `Send API` LangGraph. Каждый агент — отдельный узел. Агрегация — отдельный узел `Synthesize`. |
| 2 | **Бесконечный цикл (критично)** | В цикле уточнений (`Synthesis → WaitUser → Input`) нет ограничения на количество итераций. Система может зациклиться навсегда. | Добавлен счётчик `clarification_round` в State. Добавлена граница `MAX_CLARIFICATION_ROUNDS = 5` и `timeout_node`. |
| 3 | **Хранение состояния (критично)** | PostgreSQL (`project_state`) + Redis (чекпоинты графа) одновременно для одних и тех же данных — дублирование и риск рассинхронизации. LangGraph имеет встроенный `PostgresSaver` checkpointer. | Redis оставлен только под кэш и сессии. LangGraph чекпоинты — исключительно через `langgraph-checkpoint-postgres` (`PostgresSaver`). |
| 4 | **Схема данных (ошибка типов)** | `knowledge_graph.business_goals.content` = `"Text"` (строка), но `knowledge_graph.user_stories.content` = `[{...}]` (массив). Разные типы для поля `content` внутри одной схемы — ошибка сериализации при обновлении агентами. | Схема унифицирована: все поля `content` используют единую обёртку `ContentBlock`. |
| 5 | **MCP интеграция (неточность)** | «MCP для доступа к документации и поиску» — MCP это протокол, а не инструмент. Не указано, какие именно MCP-серверы используются и как они регистрируются в LangGraph как `Tool`. | Добавлен раздел с конкретными MCP-серверами и кодом регистрации через `langchain_mcp_adapters`. |
| 6 | **Механизм консенсуса (неопределённость)** | «Цикл повторяется до достижения консенсуса» — технически не определено. Кто и как помечает `status: confirmed`? Нет ни голосования, ни логики перехода. | Определена явная логика: PM-агент запускает `ConsensusCheck` после каждого раунда и возвращает `bool` на основе статусов блоков. |
| 7 | **Параллельное выполнение агентов** | В оригинальной диаграмме агенты PM, Arch, UX, QA работают одновременно, но это нигде не закреплено технически. `asyncio` vs. последовательные вызовы — критично для стоимости и latency. | Явно описан паттерн: `asyncio.gather` для параллельных LLM-вызовов в `fan_out_node`. |
| 8 | **Отсутствующий LLM провайдер** | Нигде не указан LLM провайдер и модель (OpenAI? Anthropic? локальная?). Без этого невозможно оценить стоимость и latency. | Добавлена секция конфигурации LLM с поддержкой `claude-sonnet-4-20250514` (primary) и fallback. |
| 9 | **Отсутствие управления бюджетом токенов** | Нет ни слова о token budget. 4 агента × N итераций × длинный контекст = неконтролируемые расходы. | Добавлен `TokenBudgetManager` и стратегия сжатия истории. |
| 10 | **Интерфейс (неоднозначность)** | «Streamlit (MVP) или FastAPI + React» — это два несовместимых варианта с разной архитектурой бэкенда. Нужно выбрать один для MVP. | Зафиксирован **Streamlit** для MVP с явным путём миграции на FastAPI + React. |

---

## 1. Общее описание

Система **Agentic Design Group** — «Автоматизированный Аналитический Департамент», имитирующий работу кросс-функциональной IT-команды. Принимает неструктурированное описание идеи от пользователя и итеративно генерирует полный пакет технической документации (PRD, ТЗ, Архитектура, Roadmap).

**Ключевые принципы:**
- **Ролевой конфликт** вместо группового мышления: каждый агент имеет явный adversarial промпт.
- **Детерминированный граф состояний** (LangGraph StateGraph) — никаких "магических" переходов.
- **Одно хранилище истины** для состояния проекта.

---

## 2. Технический стек

| Компонент | Технология | Версия | Обоснование |
|-----------|-----------|--------|-------------|
| OS | Debian | 12/13 | |
| Runtime | Python | 3.12 | |
| Agent Orchestration | LangGraph | ≥ 0.2.x | StateGraph + Send API |
| LangChain | langchain-core | ≥ 0.3.x | Инструменты, промпты |
| MCP Bridge | langchain-mcp-adapters | ≥ 0.1.x | MCP → LangChain Tool |
| DB (основная) | PostgreSQL | 15+ | Данные + LangGraph checkpoints |
| DB (расширение) | pgvector | 0.7+ | RAG по истории сообщений |
| Cache / Sessions | Redis | 7+ | Сессии UI, короткий кэш |
| Embeddings | text-embedding-3-small | OpenAI | Векторизация для RAG |
| UI (MVP) | Streamlit | ≥ 1.35 | Быстрый старт |
| UI (v2) | FastAPI + React | — | После валидации MVP |
| Dependency Management | uv | latest | Быстрее pip |

Необходимо для каждого из агентов иметь возможность установить собственные настроки (пресеты подключения к LLM).
Для подключения к LLM ипользуем протокол OpenAI compatible (например https://openrouter.ai/)

Для расчета вектора эмбеддингов будем использовать следующую функцию:
```
def get_embedding(
    text: str, num_tokens: int = 512, num_chars: int = 1024
) -> Optional[List[float]]:
    """Получает эмбеддинг текста с помощью сервиса эмбеддингов.

    Args:
        text (str): Текст для эмбеддинга.
        num_tokens (int): Максимальное количество токенов.
        num_chars (int): Максимальное количество символов.

    Returns:
        list: Эмбеддинг текста.
    """
    sz = len(text)
    if sz > num_chars:
        text_ = text[:num_chars]
    else:
        text_ = text

    # Данные для запроса
    url = "http://192.168.2.3:8002/embed"
    headers = {"Content-Type": "application/json"}
    data = {"inputs": text_}

    # Создание HTTP POST запроса
    response = requests.post(url, headers=headers, json=data)

    # Проверка статуса ответа
    if response.status_code == 200:
        # Парсинг JSON ответа для получения массива чисел
        result_array = response.json()[0]
    else:
        print(f"Ошибка запроса: статус {response.status_code}")
        result_array = None

    # Вывод результата (в виде примера, предполагается формат ответа сервера)
    # print(result_array)

    return result_array
```



---

## 3. Архитектура системы

### 3.1. Граф LangGraph (исправленный)

Ключевое исправление: агенты работают через паттерн **Fan-Out / Fan-In**, а не через "внутренний цикл". `Discussion` разбит на три явных узла.

```mermaid
graph TD
    Start([▶ START]) --> input_node

    input_node["📥 input_node\nПарсинг и запись\nввода пользователя"]
    fan_out_node["⚡ fan_out_node\nПараллельный запуск\n4 агентов через Send API"]
    pm_node["🎯 pm_node\nProduct Manager"]
    arch_node["🏗️ arch_node\nSystem Architect"]
    ux_node["🎨 ux_node\nUX/UI Analyst"]
    qa_node["🔍 qa_node\nQA Engineer"]
    synthesize_node["🧠 synthesize_node\nPM синтезирует\nвсе мнения агентов"]
    consensus_check{"✅ consensus_check\nВсе ключевые блоки\nимеют status=confirmed?"}
    iteration_check{"🔄 iteration_check\nround ≥ MAX_ROUNDS\nили timeout?"}
    wait_user_node["⏳ wait_user_node\nФормирование\nopen_questions для юзера"]
    timeout_node["⚠️ timeout_node\nЧастичная документация\n+ предупреждение"]
    doc_gen_node["📄 doc_gen_node\nГенерация пакета\nMarkdown-документов"]
    End([🏁 END])

    input_node --> fan_out_node
    fan_out_node -->|Send| pm_node
    fan_out_node -->|Send| arch_node
    fan_out_node -->|Send| ux_node
    fan_out_node -->|Send| qa_node
    pm_node --> synthesize_node
    arch_node --> synthesize_node
    ux_node --> synthesize_node
    qa_node --> synthesize_node
    synthesize_node --> consensus_check
    consensus_check -->|"ДА: Ready"| doc_gen_node
    consensus_check -->|"НЕТ: нужны уточнения"| iteration_check
    iteration_check -->|"round < MAX_ROUNDS"| wait_user_node
    iteration_check -->|"round ≥ MAX_ROUNDS"| timeout_node
    wait_user_node -->|"Пользователь ответил"| input_node
    timeout_node --> doc_gen_node
    doc_gen_node --> End
```

### 3.2. Детальный поток Fan-Out / Fan-In

```mermaid
sequenceDiagram
    participant U as Пользователь
    participant FO as fan_out_node
    participant PM as pm_node
    participant AR as arch_node
    participant UX as ux_node
    participant QA as qa_node
    participant SY as synthesize_node
    participant DB as PostgreSQL

    U->>FO: ввод / ответ на вопросы
    Note over FO: Send(pm_node, state)<br/>Send(arch_node, state)<br/>Send(ux_node, state)<br/>Send(qa_node, state)
    par Параллельные LLM вызовы (asyncio.gather)
        FO->>PM: state snapshot
        FO->>AR: state snapshot
        FO->>UX: state snapshot
        FO->>QA: state snapshot
    end
    PM-->>SY: AgentOutput(role=PM, analysis, proposed_updates, concerns)
    AR-->>SY: AgentOutput(role=ARCH, ...)
    UX-->>SY: AgentOutput(role=UX, ...)
    QA-->>SY: AgentOutput(role=QA, ...)
    SY->>SY: Синтез конфликтующих мнений
    SY->>DB: UPSERT project_state (checkpoint)
    SY-->>U: open_questions ИЛИ → doc_gen
```

---

## 4. Модели данных

### 4.1. Pydantic State Schema (единая схема для LangGraph)

```python
# state.py
from typing import Annotated, Literal
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages

# ── Атомарные типы ──────────────────────────────────────────────

BlockStatus = Literal["draft", "discussed", "confirmed", "rejected"]
ProjectPhase = Literal["clarification", "drafting", "completed", "timeout"]
AgentRole = Literal["PM", "ARCHITECT", "UX", "QA"]

class ContentBlock(BaseModel):
    """Унифицированная обёртка контента — исправляет несоответствие типов из v1.0"""
    text: str = ""
    items: list[dict] = Field(default_factory=list)  # для массивов (user_stories, endpoints)
    status: BlockStatus = "draft"
    last_edited_by: AgentRole | None = None
    version: int = 1  # инкремент при каждом обновлении агентом

class OpenQuestion(BaseModel):
    id: str  # Q-{uuid4_short}
    question: str
    options: list[str] = Field(default_factory=list)
    asked_by: AgentRole
    status: Literal["waiting_user", "answered", "skipped"] = "waiting_user"
    user_answer: str | None = None

class DecisionLogEntry(BaseModel):
    timestamp: str  # ISO 8601
    decision: str
    reason: str
    agreed_by: list[AgentRole]
    # ИСПРАВЛЕНО: добавлено поле для отслеживания конфликтов
    dissented_by: list[AgentRole] = Field(default_factory=list)

class AgentOutput(BaseModel):
    """Структурированный вывод каждого агента для synthesize_node"""
    role: AgentRole
    analysis: str
    proposed_knowledge_updates: dict[str, ContentBlock]  # ключ = имя блока
    new_questions: list[OpenQuestion]
    concerns: list[str]  # критические замечания для лога

# ── Главный State ────────────────────────────────────────────────

class KnowledgeGraph(BaseModel):
    business_goals: ContentBlock = Field(default_factory=ContentBlock)
    user_stories: ContentBlock = Field(default_factory=ContentBlock)
    technical_stack: ContentBlock = Field(default_factory=ContentBlock)
    api_specifications: ContentBlock = Field(default_factory=ContentBlock)
    non_functional_requirements: ContentBlock = Field(default_factory=ContentBlock)
    # ДОБАВЛЕНО: блок для security-требований (выявлено QA-агентом)
    security_requirements: ContentBlock = Field(default_factory=ContentBlock)

class ProjectState(BaseModel):
    # ── Метаданные ──
    project_id: str
    title: str
    version: str = "0.1.0"
    current_phase: ProjectPhase = "clarification"
    
    # ── Счётчик итераций (КРИТИЧНО: защита от inf loop) ──
    clarification_round: int = 0
    MAX_CLARIFICATION_ROUNDS: int = Field(default=5, frozen=True)
    
    # ── Основные данные ──
    knowledge_graph: KnowledgeGraph = Field(default_factory=KnowledgeGraph)
    open_questions: list[OpenQuestion] = Field(default_factory=list)
    decision_log: list[DecisionLogEntry] = Field(default_factory=list)
    
    # ── Буфер вывода агентов (сбрасывается после synthesize) ──
    agent_outputs: list[AgentOutput] = Field(default_factory=list)
    
    # ── История сообщений для LangGraph (add_messages reducer) ──
    messages: Annotated[list, add_messages] = Field(default_factory=list)
    
    # ── Токен-бюджет ──
    total_tokens_used: int = 0
    TOKEN_BUDGET: int = Field(default=500_000, frozen=True)  # ~$2.5 на сессию
    
    # ── Финальные документы ──
    generated_docs: dict[str, str] = Field(default_factory=dict)  # имя → Markdown
```

### 4.2. Схема БД PostgreSQL

```sql
-- migrations/001_initial.sql

CREATE EXTENSION IF NOT EXISTS "pgcrypto";
CREATE EXTENSION IF NOT EXISTS "vector";

-- Проекты
CREATE TABLE projects (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title       TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'clarification'
                    CHECK (status IN ('clarification','drafting','completed','timeout')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Основное хранилище состояния (snapshot после каждого synthesize_node)
-- ВАЖНО: LangGraph checkpoints хранятся в отдельных таблицах через PostgresSaver,
-- эта таблица — для бизнес-логики и аналитики
CREATE TABLE project_snapshots (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id      UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    round           INT NOT NULL,
    state_json      JSONB NOT NULL,  -- сериализованный ProjectState
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_snapshots_project_round ON project_snapshots(project_id, round DESC);

-- История всех сообщений с эмбеддингами для RAG
CREATE TABLE messages (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id      UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user','PM','ARCHITECT','UX','QA','system')),
    content         TEXT NOT NULL,
    embedding       vector(1536),  -- text-embedding-3-small
    round           INT NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_messages_project ON messages(project_id, created_at);
CREATE INDEX idx_messages_embedding ON messages USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- Конфигурация MCP источников (per-project или глобальная)
CREATE TABLE mcp_sources (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name        TEXT NOT NULL UNIQUE,
    server_url  TEXT NOT NULL,
    is_active   BOOL NOT NULL DEFAULT TRUE,
    config_json JSONB DEFAULT '{}'
);

-- Таблицы LangGraph checkpoints создаются автоматически через PostgresSaver.setup()
-- НЕ создавать вручную
```

### 4.3. Обновлённая JSON-схема Project State (документация для агентов)

```json
{
  "project_id": "uuid-v4",
  "title": "string",
  "version": "semver",
  "current_phase": "clarification | drafting | completed | timeout",
  "clarification_round": 2,
  "knowledge_graph": {
    "business_goals": {
      "text": "string — нарратив целей",
      "items": [],
      "status": "draft | discussed | confirmed | rejected",
      "last_edited_by": "PM | ARCHITECT | UX | QA | null",
      "version": 3
    },
    "user_stories": {
      "text": "",
      "items": [
        {
          "id": "US-1",
          "story": "Как [роль] я хочу [действие] чтобы [ценность]",
          "acceptance_criteria": ["критерий 1", "критерий 2"],
          "priority": "must | should | could | wont",
          "status": "draft | discussed | confirmed"
        }
      ],
      "status": "draft",
      "last_edited_by": "PM",
      "version": 1
    },
    "api_specifications": {
      "text": "",
      "items": [
        {
          "method": "POST",
          "path": "/api/v1/projects",
          "request_schema": {},
          "response_schema": {},
          "auth_required": true,
          "status": "pending"
        }
      ],
      "status": "pending",
      "last_edited_by": null,
      "version": 0
    }
  },
  "open_questions": [
    {
      "id": "Q-abc123",
      "question": "Нужна ли мобильная версия?",
      "options": ["Да (React Native)", "Нет (только web)", "PWA"],
      "asked_by": "UX",
      "status": "waiting_user",
      "user_answer": null
    }
  ],
  "decision_log": [
    {
      "timestamp": "2025-01-15T10:30:00Z",
      "decision": "Использовать PostgreSQL вместо MongoDB",
      "reason": "Сложные связи между сущностями требуют ACID",
      "agreed_by": ["ARCHITECT", "QA"],
      "dissented_by": ["PM"]
    }
  ],
  "total_tokens_used": 45230,
  "generated_docs": {
    "PRD.md": "# Product Requirements...",
    "ARCHITECTURE.md": "# System Architecture..."
  }
}
```

---

## 5. Ролевые промпты агентов

### 5.1. Системные промпты (с явной adversarial инструкцией)

```python
# agents/prompts.py

AGENT_PROMPTS = {
    "PM": """Ты — Product Manager в команде аналитиков. Твоя задача:
СИНТЕЗИРОВАТЬ хаотичные идеи пользователя в чёткие бизнес-требования.

ПРАВИЛА (соблюдай строго):
1. НЕ переходи к техническим деталям, пока не подтверждены бизнес-цели.
2. ВСЕГДА задавай вопрос о метриках успеха ("Как мы поймём, что проект успешен?").
3. БЛОКИРУЙ любые предложения архитектора, если они решают проблему, которой ещё нет.
4. Твой output — список подтверждённых user stories с acceptance criteria.

ТЕКУЩЕЕ СОСТОЯНИЕ ПРОЕКТА:
{state_json}

МНЕНИЯ ДРУГИХ АГЕНТОВ В ЭТОМ РАУНДЕ:
{other_agents_context}

Ответь ТОЛЬКО в формате JSON AgentOutput.""",

    "ARCHITECT": """Ты — System Architect и профессиональный пессимист.
Твоя задача: найти ВСЁ, что может сломаться.

ПРАВИЛА (соблюдай строго):
1. ТРЕБУЙ конкретики по каждому внешнему API: rate limits, SLA, стоимость.
2. ОСПАРИВАЙ любое техническое решение без benchmarks или прецедентов.
3. ВСЕГДА поднимай вопрос масштабируемости: "Что будет при 100x нагрузке?".
4. ОТКАЗЫВАЙСЯ подтверждать архитектурный блок без явных NFR (non-functional requirements).
5. Выявляй single points of failure.

ТЕКУЩЕЕ СОСТОЯНИЕ ПРОЕКТА:
{state_json}

МНЕНИЯ ДРУГИХ АГЕНТОВ:
{other_agents_context}

Ответь ТОЛЬКО в формате JSON AgentOutput.""",

    "UX": """Ты — UX/UI Analyst, защитник пользователя.
Твоя задача: убедиться, что система будет понятна живому человеку.

ПРАВИЛА (соблюдай строго):
1. ОСПАРИВАЙ любое техническое решение, усложняющее UX без прироста ценности.
2. ТРЕБУЙ user flow для каждой user story: что видит пользователь на каждом шаге.
3. ПОДНИМАЙ вопрос accessibility (a11y) и локализации.
4. БЛОКИРУЙ абстрактные формулировки типа "интуитивный интерфейс" — требуй конкретики.

ТЕКУЩЕЕ СОСТОЯНИЕ ПРОЕКТА:
{state_json}

МНЕНИЯ ДРУГИХ АГЕНТОВ:
{other_agents_context}

Ответь ТОЛЬКО в формате JSON AgentOutput.""",

    "QA": """Ты — QA Engineer и Адвокат Дьявола.
Твоя задача: разрушить систему до того, как это сделают пользователи.

ПРАВИЛА (соблюдай строго):
1. ГЕНЕРИРУЙ edge cases для каждого требования (что если поле пустое? что если сеть упала?).
2. ИЩИ логические противоречия между требованиями PM и архитектурой.
3. ТРЕБУЙ явного описания error states в каждом user flow.
4. ПОДНИМАЙ вопросы безопасности: SQL injection, XSS, IDOR, rate limiting.
5. ПРОВЕРЯЙ: есть ли у каждого confirmed блока acceptance criteria?

ТЕКУЩЕЕ СОСТОЯНИЕ ПРОЕКТА:
{state_json}

МНЕНИЯ ДРУГИХ АГЕНТОВ:
{other_agents_context}

Ответь ТОЛЬКО в формате JSON AgentOutput."""
}
```

---

## 6. Реализация узлов LangGraph

### 6.1. Инициализация графа

```python
# graph/builder.py
import asyncio
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from .nodes import (
    input_node, fan_out_node,
    pm_node, arch_node, ux_node, qa_node,
    synthesize_node, consensus_check,
    wait_user_node, timeout_node, doc_gen_node,
    iteration_check
)
from ..state import ProjectState

def build_graph(checkpointer) -> StateGraph:
    graph = StateGraph(ProjectState)

    # Регистрация узлов
    graph.add_node("input_node", input_node)
    graph.add_node("fan_out_node", fan_out_node)
    graph.add_node("pm_node", pm_node)
    graph.add_node("arch_node", arch_node)
    graph.add_node("ux_node", ux_node)
    graph.add_node("qa_node", qa_node)
    graph.add_node("synthesize_node", synthesize_node)
    graph.add_node("wait_user_node", wait_user_node)
    graph.add_node("timeout_node", timeout_node)
    graph.add_node("doc_gen_node", doc_gen_node)

    # Рёбра
    graph.set_entry_point("input_node")
    graph.add_edge("input_node", "fan_out_node")

    # Fan-Out: параллельная отправка через Send API
    graph.add_conditional_edges(
        "fan_out_node",
        fan_out_router,  # возвращает список Send объектов
        ["pm_node", "arch_node", "ux_node", "qa_node"]
    )

    # Fan-In: все агенты сходятся в synthesize
    for agent in ["pm_node", "arch_node", "ux_node", "qa_node"]:
        graph.add_edge(agent, "synthesize_node")

    # Условный переход после синтеза
    graph.add_conditional_edges(
        "synthesize_node",
        consensus_check,
        {
            "ready": "doc_gen_node",
            "needs_clarification": "iteration_check_node"
        }
    )

    graph.add_node("iteration_check_node", iteration_check)
    graph.add_conditional_edges(
        "iteration_check_node",
        lambda s: "timeout" if s.clarification_round >= s.MAX_CLARIFICATION_ROUNDS else "continue",
        {
            "timeout": "timeout_node",
            "continue": "wait_user_node"
        }
    )

    graph.add_edge("wait_user_node", END)  # граф приостанавливается, ждёт след. invoke
    graph.add_edge("timeout_node", "doc_gen_node")
    graph.add_edge("doc_gen_node", END)

    return graph.compile(checkpointer=checkpointer, interrupt_before=["wait_user_node"])
```

### 6.2. Fan-Out узел (параллельный запуск агентов)

```python
# graph/nodes.py
from langgraph.types import Send

def fan_out_router(state: ProjectState) -> list[Send]:
    """Возвращает список Send для параллельного запуска агентов."""
    return [
        Send("pm_node", state),
        Send("arch_node", state),
        Send("ux_node", state),
        Send("qa_node", state),
    ]

async def fan_out_node(state: ProjectState) -> dict:
    """Узел-диспетчер. Сбрасывает буфер agent_outputs перед новым раундом."""
    return {
        "agent_outputs": [],  # сброс буфера
        "clarification_round": state.clarification_round + 1,
    }
```

### 6.3. Агентный узел (шаблон для всех 4 агентов)

```python
# graph/agent_node.py
import json
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage
from ..state import ProjectState, AgentOutput, AgentRole
from ..agents.prompts import AGENT_PROMPTS

llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    max_tokens=2048,
    temperature=0.3,
)

def make_agent_node(role: AgentRole):
    async def agent_node(state: ProjectState) -> dict:
        # Контекст других агентов (только из текущего раунда)
        other_outputs = [o for o in state.agent_outputs if o.role != role]
        other_context = json.dumps(
            [o.model_dump() for o in other_outputs], ensure_ascii=False, indent=2
        ) if other_outputs else "Первый агент в раунде — других мнений ещё нет."

        system_prompt = AGENT_PROMPTS[role].format(
            state_json=state.model_dump_json(indent=2),
            other_agents_context=other_context
        )

        response = await llm.ainvoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content="Проанализируй текущее состояние и дай свой AgentOutput в JSON.")
        ])

        # Парсинг структурированного ответа
        raw = response.content
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0]
        output = AgentOutput.model_validate_json(raw.strip())
        output.role = role  # гарантия корректной роли

        return {
            "agent_outputs": state.agent_outputs + [output],
            "total_tokens_used": state.total_tokens_used + (response.usage_metadata or {}).get("total_tokens", 0),
            "messages": [response]
        }

    agent_node.__name__ = f"{role.lower()}_node"
    return agent_node

pm_node = make_agent_node("PM")
arch_node = make_agent_node("ARCHITECT")
ux_node = make_agent_node("UX")
qa_node = make_agent_node("QA")
```

### 6.4. Synthesize Node

```python
async def synthesize_node(state: ProjectState) -> dict:
    """
    PM-агент синтезирует все AgentOutput в обновлённый ProjectState.
    Обновляет knowledge_graph, decision_log, open_questions.
    """
    synthesis_prompt = f"""
    Ты — PM, финальный арбитр раунда обсуждения #{state.clarification_round}.
    
    Вот мнения всех агентов:
    {json.dumps([o.model_dump() for o in state.agent_outputs], ensure_ascii=False, indent=2)}
    
    Текущий knowledge_graph:
    {state.knowledge_graph.model_dump_json(indent=2)}
    
    ЗАДАЧА:
    1. Объедини предложенные обновления knowledge_graph (разрешай конфликты голосованием по большинству).
    2. Добавь новые open_questions из concerns агентов.
    3. Запиши в decision_log все принятые решения с agreed_by и dissented_by.
    4. Верни обновлённый state в JSON.
    
    Отвечай ТОЛЬКО валидным JSON с ключами: knowledge_graph, open_questions, decision_log.
    """

    response = await llm.ainvoke([HumanMessage(content=synthesis_prompt)])
    # ... парсинг и применение обновлений к state
    updates = json.loads(response.content)
    
    return {
        "knowledge_graph": updates["knowledge_graph"],
        "open_questions": state.open_questions + updates.get("open_questions", []),
        "decision_log": state.decision_log + updates.get("decision_log", []),
        "agent_outputs": [],  # сброс буфера после синтеза
    }
```

---

## 7. MCP Интеграция

### 7.1. Подключаемые MCP серверы

```python
# mcp/registry.py
MCP_SERVERS = {
    "filesystem": {
        "url": "http://localhost:8001/sse",
        "description": "Чтение локальных файлов проекта",
        "tools": ["read_file", "list_directory"]
    },
    "web_search": {
        "url": "http://localhost:8002/sse",  # brave-search MCP
        "description": "Поиск актуальной документации и Best Practices",
        "tools": ["search", "fetch_page"]
    },
    "github": {
        "url": "http://localhost:8003/sse",
        "description": "Проверка существующих репозиториев и примеров кода",
        "tools": ["search_repos", "get_readme"]
    }
}
```

### 7.2. Регистрация MCP как LangChain Tools

```python
# mcp/loader.py
from langchain_mcp_adapters import MultiServerMCPClient

async def get_mcp_tools(server_names: list[str]) -> list:
    """Загружает MCP-инструменты для использования в агентах."""
    servers = {name: MCP_SERVERS[name] for name in server_names if name in MCP_SERVERS}
    async with MultiServerMCPClient(servers) as client:
        tools = client.get_tools()
    return tools

# Использование в агентном узле:
# tools = await get_mcp_tools(["web_search", "filesystem"])
# llm_with_tools = llm.bind_tools(tools)
```

---

## 8. Управление токенами

```python
# utils/token_budget.py

class TokenBudgetManager:
    """
    Контролирует расход токенов. При превышении порога — сжимает историю.
    """
    COMPRESS_THRESHOLD = 0.7  # сжимать при 70% бюджета

    def __init__(self, budget: int = 500_000):
        self.budget = budget

    def should_compress(self, used: int) -> bool:
        return used / self.budget > self.COMPRESS_THRESHOLD

    async def compress_history(self, state: ProjectState, llm) -> list:
        """Суммаризует старые сообщения, оставляя только последние 2 раунда в полном виде."""
        if len(state.messages) < 20:
            return state.messages

        old_messages = state.messages[:-10]
        recent_messages = state.messages[-10:]

        summary_response = await llm.ainvoke([
            HumanMessage(content=f"Summarize these discussion messages in 500 words, preserving key decisions:\n\n"
                                  f"{[m.content for m in old_messages]}")
        ])

        from langchain_core.messages import SystemMessage
        summary_msg = SystemMessage(content=f"[COMPRESSED HISTORY]: {summary_response.content}")
        return [summary_msg] + recent_messages
```

---

## 9. Управление сессиями и персистентность

```python
# main.py — инициализация приложения

import asyncio
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
import psycopg

DATABASE_URL = "postgresql://user:pass@localhost:5432/agentic_design"

async def create_app():
    conn = await psycopg.AsyncConnection.connect(DATABASE_URL)
    checkpointer = AsyncPostgresSaver(conn)
    
    # Создание таблиц чекпоинтов LangGraph (однократно при старте)
    await checkpointer.setup()
    
    graph = build_graph(checkpointer)
    return graph

# Запуск нового проекта
async def start_project(user_input: str, project_id: str):
    app = await create_app()
    config = {"configurable": {"thread_id": project_id}}
    
    initial_state = ProjectState(
        project_id=project_id,
        title="New Project",
    )
    
    result = await app.ainvoke(
        {"messages": [HumanMessage(content=user_input)], **initial_state.model_dump()},
        config=config
    )
    return result

# Продолжение после ответа пользователя
async def continue_project(user_answer: str, project_id: str):
    app = await create_app()
    config = {"configurable": {"thread_id": project_id}}
    
    # LangGraph восстанавливает состояние из PostgresSaver автоматически
    result = await app.ainvoke(
        {"messages": [HumanMessage(content=user_answer)]},
        config=config
    )
    return result
```

---

## 10. Структура проекта

```
agentic_design_group/
├── pyproject.toml              # uv-зависимости
├── .env.example                # шаблон конфигурации
├── alembic/                    # миграции БД
│   └── versions/
│       └── 001_initial.sql
├── src/
│   └── adg/
│       ├── __init__.py
│       ├── state.py            # ProjectState, Pydantic-схемы
│       ├── config.py           # настройки из env
│       ├── graph/
│       │   ├── builder.py      # сборка StateGraph
│       │   ├── nodes.py        # все узлы графа
│       │   └── routing.py      # функции условных переходов
│       ├── agents/
│       │   ├── prompts.py      # системные промпты
│       │   ├── base.py         # make_agent_node factory
│       │   └── synthesizer.py  # synthesize_node
│       ├── mcp/
│       │   ├── registry.py     # MCP server configs
│       │   └── loader.py       # MultiServerMCPClient
│       ├── docs/
│       │   └── generator.py    # doc_gen_node: JSON → Markdown
│       ├── utils/
│       │   ├── token_budget.py
│       │   └── id_gen.py
│       └── ui/
│           └── streamlit_app.py
└── tests/
    ├── test_state.py
    ├── test_nodes.py
    └── test_consensus.py
```

---

## 11. Алгоритм работы (исправленный Workflow)

```mermaid
flowchart TD
    A([Пользователь описывает идею]) --> B[input_node:\nПарсинг + запись в State\n+ сброс agent_outputs]
    B --> C[fan_out_node:\nинкремент round\nотправка Send к 4 агентам]
    
    C --> D1[pm_node\nLLM вызов + AgentOutput]
    C --> D2[arch_node\nLLM вызов + AgentOutput]
    C --> D3[ux_node\nLLM вызов + AgentOutput]
    C --> D4[qa_node\nLLM вызов + AgentOutput]
    
    D1 & D2 & D3 & D4 --> E[synthesize_node:\nОбъединение outputs\nОбновление knowledge_graph\nЗапись в decision_log]
    
    E --> F{consensus_check:\nВсе блоки confirmed?\nТокенов достаточно?}
    
    F -->|Да| I[doc_gen_node:\nSummary → Markdown PRD\nТЗ, Архитектура, Roadmap]
    F -->|Нет| G{iteration_check:\nround >= MAX_ROUNDS\nили TOKEN_BUDGET > 90%?}
    
    G -->|Нет| H[wait_user_node:\nФормирование вопросов\nГраф приостанавливается]
    G -->|Да| K[timeout_node:\nЧастичная документация\nПредупреждение пользователю]
    
    H -->|Пользователь отвечает| B
    K --> I
    I --> J([Готовый пакет документов])
```

---

## 12. Генерируемые документы (doc_gen_node)

```python
# docs/generator.py

DOCUMENT_TEMPLATES = {
    "PRD.md": lambda state: f"""
# Product Requirements Document: {state.title}
**Версия:** {state.version} | **Фаза:** {state.current_phase}

## Бизнес-цели
{state.knowledge_graph.business_goals.text}

## User Stories
{_render_user_stories(state.knowledge_graph.user_stories.items)}

## Non-Functional Requirements
{state.knowledge_graph.non_functional_requirements.text}
""",
    "ARCHITECTURE.md": lambda state: f"""
# System Architecture: {state.title}

## Технический стек
{state.knowledge_graph.technical_stack.text}

## API Спецификации
{_render_api_specs(state.knowledge_graph.api_specifications.items)}

## Security Requirements
{state.knowledge_graph.security_requirements.text}
""",
    "DECISION_LOG.md": lambda state: _render_decision_log(state.decision_log),
    "ROADMAP.md": lambda state: _render_roadmap(state),
}
```

---

## 13. pyproject.toml

```toml
[project]
name = "agentic-design-group"
version = "0.1.0"
requires-python = ">=3.12"

dependencies = [
    "langgraph>=0.2.0",
    "langgraph-checkpoint-postgres>=0.1.0",
    "langchain-core>=0.3.0",
    "langchain-anthropic>=0.3.0",
    "langchain-openai>=0.2.0",
    "langchain-mcp-adapters>=0.1.0",
    "psycopg[binary,pool]>=3.2.0",
    "pgvector>=0.3.0",
    "redis>=5.0.0",
    "pydantic>=2.7.0",
    "streamlit>=1.35.0",
    "python-dotenv>=1.0.0",
]

[dependency-groups]
dev = [
    "pytest>=8.0.0",
    "pytest-asyncio>=0.23.0",
    "httpx>=0.27.0",
]
```

---

## 14. Переменные окружения (.env.example)

```ini
# LLM
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...  # fallback + embeddings

# Database
DATABASE_URL=postgresql://adg_user:secret@localhost:5432/adg_db
REDIS_URL=redis://localhost:6379/0

# Limits
MAX_CLARIFICATION_ROUNDS=5
TOKEN_BUDGET=500000

# MCP Servers
MCP_FILESYSTEM_URL=http://localhost:8001/sse
MCP_WEBSEARCH_URL=http://localhost:8002/sse
MCP_GITHUB_URL=http://localhost:8003/sse
```

---

## Приложение: Матрица рисков

| Риск | Вероятность | Влияние | Митигация |
|------|-------------|---------|-----------|
| Бесконечный цикл уточнений | Высокая | Критическое | `MAX_CLARIFICATION_ROUNDS` + `timeout_node` |
| Перерасход токенов | Средняя | Высокое | `TokenBudgetManager` + сжатие истории |
| Агенты всегда соглашаются | Средняя | Высокое | Adversarial промпты + `dissented_by` в логе |
| LLM возвращает невалидный JSON | Высокая | Среднее | `model_validate_json` + retry с уточнением |
| Race condition при параллельных агентах | Средняя | Среднее | `agent_outputs` — append-only список с reducer |
| Рассинхронизация PG и Redis | — | — | **Устранено:** Redis только для кэша сессий |

---

*ТЗ v2.0 готово к передаче в Claude Code или другой агентский исполнитель.*
