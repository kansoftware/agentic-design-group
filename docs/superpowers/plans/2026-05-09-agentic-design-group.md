# Agentic Design Group MVP Implementation Plan

> [!IMPORTANT]
> **Языковое требование:** Все комментарии в коде, docstrings и пояснения в коммитах должны быть строго на **русском языке**.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the MVP of the Agentic Design Group using LangGraph, simulating a cross-functional IT team that collaboratively generates technical documentation.

**Architecture:** LangGraph-based orchestration with Fan-Out / Fan-In pattern. Agents (PM, Architect, UX, QA) analyze user input in parallel and PM synthesizes. Postgres handles state and LangGraph checkpoints. Streamlit provides the UI.

**Tech Stack:** Python 3.12, LangGraph, LangChain, PostgreSQL (pgvector), Streamlit, uv.

## User Review Required
Please review the proposed plan below, specifically the integration of the database, LLM models (Gemini via OpenRouter), and the project structure.

## Proposed Changes

### Task 1: Project Initialization & Configuration

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `core/config.py`
- Create: `core/__init__.py`

- [ ] **Step 1: Create configuration files**

```toml
# pyproject.toml
[project]
name = "agentic-design-group"
version = "0.1.0"
description = "Automated Analytical Department"
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
    "langchain-core>=0.3.0",
    "langgraph>=0.2.0",
    "langchain-openai>=0.2.0",
    "langchain-mcp-adapters>=0.1.0",
    "pydantic>=2.0.0",
    "psycopg[binary]>=3.0.0",
    "langgraph-checkpoint-postgres",
    "streamlit>=1.35.0",
    "requests",
]
```

```env
# .env.example
OPENROUTER_API_KEY=your_api_key_here
DEFAULT_LLM_MODEL=google/gemini-3-flash-preview
PM_LLM_MODEL=google/gemini-3.1-pro-preview
POSTGRES_URL=postgresql://user:pass@localhost:5432/agentic_design
EMBEDDING_SERVICE_URL=http://192.168.2.3:8002/embed
```

```python
# core/config.py
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    DEFAULT_LLM_MODEL = os.getenv("DEFAULT_LLM_MODEL", "google/gemini-3-flash-preview")
    PM_LLM_MODEL = os.getenv("PM_LLM_MODEL", "google/gemini-3.1-pro-preview")
    POSTGRES_URL = os.getenv("POSTGRES_URL", "postgresql://user:pass@localhost:5432/agentic_design")
    EMBEDDING_SERVICE_URL = os.getenv("EMBEDDING_SERVICE_URL", "http://192.168.2.3:8002/embed")
```

- [ ] **Step 2: Commit initialization**
```bash
git add pyproject.toml .env.example core/config.py
git commit -m "chore: initialize project and configuration"
```

### Task 2: Database Schema & Client

**Files:**
- Create: `db/schema.sql`
- Create: `db/client.py`
- Create: `db/__init__.py`

- [ ] **Step 1: Write SQL schema**

```sql
-- db/schema.sql
CREATE EXTENSION IF NOT EXISTS "pgcrypto";
CREATE EXTENSION IF NOT EXISTS "vector";

CREATE TABLE IF NOT EXISTS projects (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title       TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'clarification'
                    CHECK (status IN ('clarification','drafting','completed','timeout')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS project_snapshots (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id      UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    round           INT NOT NULL,
    state_json      JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_snapshots_project_round ON project_snapshots(project_id, round DESC);

CREATE TABLE IF NOT EXISTS messages (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id      UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user','PM','ARCHITECT','UX','QA','system')),
    content         TEXT NOT NULL,
    embedding       vector(1536),
    round           INT NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_messages_project ON messages(project_id, created_at);

CREATE TABLE IF NOT EXISTS mcp_sources (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name        TEXT NOT NULL UNIQUE,
    server_url  TEXT NOT NULL,
    is_active   BOOL NOT NULL DEFAULT TRUE,
    config_json JSONB DEFAULT '{}'
);
```

- [ ] **Step 2: Write basic DB client for setup**
```python
# db/client.py
import psycopg
from core.config import Config

async def setup_database():
    """Execute schema.sql to initialize database tables."""
    async with await psycopg.AsyncConnection.connect(Config.POSTGRES_URL) as conn:
        with open("db/schema.sql", "r") as f:
            sql = f.read()
        await conn.execute(sql)
        await conn.commit()
```

- [ ] **Step 3: Commit DB setup**
```bash
git add db/schema.sql db/client.py
git commit -m "feat: database schema and client setup"
```

### Task 3: State Schemas (Pydantic)

**Files:**
- Create: `core/state.py`

- [ ] **Step 1: Write State Schema (from TZ v2)**

```python
# core/state.py
from typing import Annotated, Literal
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages

BlockStatus = Literal["draft", "discussed", "confirmed", "rejected"]
ProjectPhase = Literal["clarification", "drafting", "completed", "timeout"]
AgentRole = Literal["PM", "ARCHITECT", "UX", "QA"]

class ContentBlock(BaseModel):
    text: str = ""
    items: list[dict] = Field(default_factory=list)
    status: BlockStatus = "draft"
    last_edited_by: AgentRole | None = None
    version: int = 1

class OpenQuestion(BaseModel):
    id: str
    question: str
    options: list[str] = Field(default_factory=list)
    asked_by: AgentRole
    status: Literal["waiting_user", "answered", "skipped"] = "waiting_user"
    user_answer: str | None = None

class DecisionLogEntry(BaseModel):
    timestamp: str
    decision: str
    reason: str
    agreed_by: list[AgentRole]
    dissented_by: list[AgentRole] = Field(default_factory=list)

class AgentOutput(BaseModel):
    role: AgentRole
    analysis: str
    proposed_knowledge_updates: dict[str, ContentBlock]
    new_questions: list[OpenQuestion]
    concerns: list[str]

class KnowledgeGraph(BaseModel):
    business_goals: ContentBlock = Field(default_factory=ContentBlock)
    user_stories: ContentBlock = Field(default_factory=ContentBlock)
    technical_stack: ContentBlock = Field(default_factory=ContentBlock)
    api_specifications: ContentBlock = Field(default_factory=ContentBlock)
    non_functional_requirements: ContentBlock = Field(default_factory=ContentBlock)
    security_requirements: ContentBlock = Field(default_factory=ContentBlock)

class ProjectState(BaseModel):
    project_id: str
    title: str
    version: str = "0.1.0"
    current_phase: ProjectPhase = "clarification"
    
    clarification_round: int = 0
    MAX_CLARIFICATION_ROUNDS: int = Field(default=5, frozen=True)
    
    knowledge_graph: KnowledgeGraph = Field(default_factory=KnowledgeGraph)
    open_questions: list[OpenQuestion] = Field(default_factory=list)
    decision_log: list[DecisionLogEntry] = Field(default_factory=list)
    
    agent_outputs: list[AgentOutput] = Field(default_factory=list)
    messages: Annotated[list, add_messages] = Field(default_factory=list)
    
    total_tokens_used: int = 0
    TOKEN_BUDGET: int = Field(default=500_000, frozen=True)
    generated_docs: dict[str, str] = Field(default_factory=dict)
```

- [ ] **Step 2: Commit state schemas**
```bash
git add core/state.py
git commit -m "feat: implement pydantic state schemas"
```

### Task 4: Agents, LLMs & Prompts

**Files:**
- Create: `agents/__init__.py`
- Create: `agents/llm.py`
- Create: `agents/prompts.py`

- [ ] **Step 1: Setup OpenRouter LLM clients**

```python
# agents/llm.py
from langchain_openai import ChatOpenAI
from core.config import Config

def get_llm(is_pm: bool = False):
    model_name = Config.PM_LLM_MODEL if is_pm else Config.DEFAULT_LLM_MODEL
    return ChatOpenAI(
        model=model_name,
        api_key=Config.OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.3,
        max_tokens=2048,
    )
```

- [ ] **Step 2: Define Prompts**

```python
# agents/prompts.py

AGENT_PROMPTS = {
    "PM": """Ты — Product Manager в команде аналитиков. Твоя задача:
СИНТЕЗИРОВАТЬ хаотичные идеи пользователя в чёткие бизнес-требования.
ПРАВИЛА:
1. НЕ переходи к техническим деталям, пока не подтверждены бизнес-цели.
2. ВСЕГДА задавай вопрос о метриках успеха.
3. БЛОКИРУЙ предложения архитектора, решающие проблему, которой нет.
4. Твой output — список подтверждённых user stories с acceptance criteria.

ТЕКУЩЕЕ СОСТОЯНИЕ ПРОЕКТА:
{state_json}

МНЕНИЯ ДРУГИХ АГЕНТОВ В ЭТОМ РАУНДЕ:
{other_agents_context}

Ответь ТОЛЬКО в формате JSON AgentOutput.""",

    "ARCHITECT": """Ты — System Architect.
Твоя задача: найти ВСЁ, что может сломаться.
ПРАВИЛА:
1. ТРЕБУЙ конкретики по каждому внешнему API.
2. ОСПАРИВАЙ любое техническое решение без benchmarks.
3. ВСЕГДА поднимай вопрос масштабируемости.
4. ОТКАЗЫВАЙСЯ подтверждать блок без явных NFR.

ТЕКУЩЕЕ СОСТОЯНИЕ ПРОЕКТА:
{state_json}

МНЕНИЯ ДРУГИХ АГЕНТОВ:
{other_agents_context}

Ответь ТОЛЬКО в формате JSON AgentOutput.""",

    "UX": """Ты — UX/UI Analyst.
Твоя задача: убедиться, что система будет понятна.
ПРАВИЛА:
1. ОСПАРИВАЙ техническое решение, усложняющее UX.
2. ТРЕБУЙ user flow для каждой user story.
3. ПОДНИМАЙ вопрос accessibility.

ТЕКУЩЕЕ СОСТОЯНИЕ ПРОЕКТА:
{state_json}

МНЕНИЯ ДРУГИХ АГЕНТОВ:
{other_agents_context}

Ответь ТОЛЬКО в формате JSON AgentOutput.""",

    "QA": """Ты — QA Engineer.
Твоя задача: разрушить систему.
ПРАВИЛА:
1. ГЕНЕРИРУЙ edge cases.
2. ИЩИ противоречия.
3. ТРЕБУЙ описания error states.
4. ПОДНИМАЙ вопросы безопасности.

ТЕКУЩЕЕ СОСТОЯНИЕ ПРОЕКТА:
{state_json}

МНЕНИЯ ДРУГИХ АГЕНТОВ:
{other_agents_context}

Ответь ТОЛЬКО в формате JSON AgentOutput."""
}
```

- [ ] **Step 3: Commit Agents & LLMs**
```bash
git add agents/llm.py agents/prompts.py
git commit -m "feat: define LLM instances and agent prompts"
```

### Task 5: MCP Integration

**Files:**
- Create: `mcp/__init__.py`
- Create: `mcp/registry.py`
- Create: `mcp/loader.py`

- [ ] **Step 1: Write MCP Registry and Loader**

```python
# mcp/registry.py
MCP_SERVERS = {
    "filesystem": {
        "url": "http://localhost:8001/sse",
        "description": "Чтение файлов",
        "tools": ["read_file", "list_directory"]
    },
    "web_search": {
        "url": "http://localhost:8002/sse",
        "description": "Поиск документации",
        "tools": ["search", "fetch_page"]
    },
    "github": {
        "url": "http://localhost:8003/sse",
        "description": "Поиск примеров кода",
        "tools": ["search_repos", "get_readme"]
    }
}
```

```python
# mcp/loader.py
from langchain_mcp_adapters.client import MultiServerMCPClient
from .registry import MCP_SERVERS

async def get_mcp_tools(server_names: list[str]) -> list:
    servers = {name: MCP_SERVERS[name] for name in server_names if name in MCP_SERVERS}
    if not servers:
        return []
    try:
        async with MultiServerMCPClient(servers) as client:
            tools = client.get_tools()
        return tools
    except Exception as e:
        print(f"Warning: Failed to load MCP tools: {e}")
        return []
```

- [ ] **Step 2: Commit MCP setup**
```bash
git add mcp/registry.py mcp/loader.py
git commit -m "feat: setup MCP registry and loader"
```

### Task 6: LangGraph Graph Nodes

**Files:**
- Create: `graph/__init__.py`
- Create: `graph/nodes.py`

- [ ] **Step 1: Implement Nodes**

```python
# graph/nodes.py
import json
from langchain_core.messages import SystemMessage, HumanMessage
from core.state import ProjectState, AgentOutput, AgentRole
from agents.prompts import AGENT_PROMPTS
from agents.llm import get_llm
from langgraph.types import Send

def fan_out_router(state: ProjectState) -> list[Send]:
    return [
        Send("pm_node", state),
        Send("arch_node", state),
        Send("ux_node", state),
        Send("qa_node", state),
    ]

async def fan_out_node(state: ProjectState) -> dict:
    return {
        "agent_outputs": [],
        "clarification_round": state.clarification_round + 1,
    }

def make_agent_node(role: AgentRole):
    async def agent_node(state: ProjectState) -> dict:
        llm = get_llm(is_pm=(role == "PM"))
        other_outputs = [o for o in state.agent_outputs if o.role != role]
        other_context = json.dumps([o.model_dump() for o in other_outputs], ensure_ascii=False) if other_outputs else "Первый агент"
        
        system_prompt = AGENT_PROMPTS[role].format(
            state_json=state.model_dump_json(),
            other_agents_context=other_context
        )
        
        response = await llm.ainvoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content="Дай свой AgentOutput в JSON.")
        ])
        
        raw = response.content
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0]
        output = AgentOutput.model_validate_json(raw.strip())
        output.role = role
        
        # Langgraph standard pattern uses reducer, here we simulate appending
        current_outputs = state.agent_outputs.copy()
        current_outputs.append(output)
        
        return {
            "agent_outputs": current_outputs,
            "messages": [response]
        }
    agent_node.__name__ = f"{role.lower()}_node"
    return agent_node

pm_node = make_agent_node("PM")
arch_node = make_agent_node("ARCHITECT")
ux_node = make_agent_node("UX")
qa_node = make_agent_node("QA")

async def synthesize_node(state: ProjectState) -> dict:
    llm = get_llm(is_pm=True)
    prompt = f"Ты PM. Объедини мнения: {json.dumps([o.model_dump() for o in state.agent_outputs], ensure_ascii=False)}. Верни JSON с knowledge_graph, open_questions, decision_log."
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    
    raw = response.content
    if "```json" in raw:
        raw = raw.split("```json")[1].split("```")[0]
    updates = json.loads(raw.strip())
    
    return {
        "knowledge_graph": updates.get("knowledge_graph", state.knowledge_graph),
        "open_questions": updates.get("open_questions", []),
        "decision_log": updates.get("decision_log", []),
        "agent_outputs": [],
    }

def consensus_check(state: ProjectState) -> str:
    if any(q.status == "waiting_user" for q in state.open_questions):
        return "needs_clarification"
    return "ready"

def iteration_check(state: ProjectState) -> str:
    if state.clarification_round >= state.MAX_CLARIFICATION_ROUNDS:
        return "timeout"
    return "continue"

async def input_node(state: ProjectState) -> dict:
    return {}

async def wait_user_node(state: ProjectState) -> dict:
    return {}

async def timeout_node(state: ProjectState) -> dict:
    return {"current_phase": "timeout"}

async def doc_gen_node(state: ProjectState) -> dict:
    return {"current_phase": "completed", "generated_docs": {"PRD.md": "# Generated Document"}}
```

- [ ] **Step 2: Commit Nodes**
```bash
git add graph/nodes.py
git commit -m "feat: implement langgraph node functions"
```

### Task 7: Graph Builder

**Files:**
- Create: `graph/builder.py`

- [ ] **Step 1: Write graph builder**

```python
# graph/builder.py
from langgraph.graph import StateGraph, END
from core.state import ProjectState
from .nodes import (
    input_node, fan_out_node, fan_out_router,
    pm_node, arch_node, ux_node, qa_node,
    synthesize_node, consensus_check, iteration_check,
    wait_user_node, timeout_node, doc_gen_node
)

def build_graph(checkpointer=None):
    graph = StateGraph(ProjectState)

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

    graph.set_entry_point("input_node")
    graph.add_edge("input_node", "fan_out_node")

    graph.add_conditional_edges("fan_out_node", fan_out_router, ["pm_node", "arch_node", "ux_node", "qa_node"])

    for agent in ["pm_node", "arch_node", "ux_node", "qa_node"]:
        graph.add_edge(agent, "synthesize_node")

    graph.add_conditional_edges("synthesize_node", consensus_check, {"ready": "doc_gen_node", "needs_clarification": "wait_user_node"})
    
    graph.add_edge("wait_user_node", END)
    graph.add_edge("timeout_node", "doc_gen_node")
    graph.add_edge("doc_gen_node", END)

    if checkpointer:
        return graph.compile(checkpointer=checkpointer, interrupt_before=["wait_user_node"])
    return graph.compile(interrupt_before=["wait_user_node"])
```

- [ ] **Step 2: Commit Graph Builder**
```bash
git add graph/builder.py
git commit -m "feat: implement langgraph workflow builder"
```

### Task 8: Basic Streamlit MVP Entrypoint

**Files:**
- Create: `ui/__init__.py`
- Create: `ui/app.py`

- [ ] **Step 1: Write Streamlit Interface**

```python
# ui/app.py
import streamlit as st
import asyncio
from core.state import ProjectState
from graph.builder import build_graph

graph = build_graph()

st.title("Agentic Design Group")

if "project_state" not in st.session_state:
    st.session_state.project_state = ProjectState(project_id="test-123", title="New MVP")

user_input = st.text_area("Введите вашу идею:")

if st.button("Отправить"):
    with st.spinner("Агенты работают..."):
        async def run_graph():
            initial_state = st.session_state.project_state.model_dump()
            result = await graph.ainvoke(initial_state)
            return result
            
        result = asyncio.run(run_graph())
        st.session_state.project_state = ProjectState(**result)
        st.success("Итерация завершена!")

st.json(st.session_state.project_state.model_dump())
```

- [ ] **Step 2: Commit Streamlit App**
```bash
git add ui/app.py
git commit -m "feat: basic streamlit app for testing graph execution"
```

## Verification Plan

- Run `uv sync` or `pip install -r requirements.txt` to ensure dependencies install correctly.
- Ensure `streamlit run ui/app.py` loads the UI successfully.
- Trigger a workflow run through the UI and monitor console logs for errors.
- Confirm successful LLM API calls via OpenRouter and valid state updates in the UI output.
