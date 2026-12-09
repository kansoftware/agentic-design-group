@./skills/using-superpowers/SKILL.md
@./skills/using-superpowers/references/gemini-tools.md

# Проект: Agentic Design Group (MVP)

Этот файл содержит контекст для работы AI-ассистента (Antigravity) в данном репозитории.

## Реализованная архитектура (MVP)

Проект представляет собой LangGraph-приложение для автоматизированного сбора и анализа требований.

### Основные компоненты:
1. **LangGraph Workflow:** 
   - Паттерн: Fan-Out/Fan-In для параллельной работы агентов. Один запуск графа — один раунд обсуждения; чекпоинтера и прерываний нет, состояние между раундами хранится в БД (`project_snapshots`).
   - Узлы (`src/agentic_design_group/graph/`): `start_round`, `analyze_*` (4 агента параллельно), `analysis_done`, `critique_*` (4 агента параллельно, фаза отключается `DEBATE_ENABLED=false`), `synthesize`, `timeout`, `doc_gen`.
2. **Агенты (OpenRouter/Gemini):**
   - **PM (google/gemini-3.1-pro-preview):** Синтез и финальные решения.
   - **Flash-агенты (google/gemini-3-flash-preview):** Architect, UX, QA.
3. **Состояние (State):**
   - Единая Pydantic-модель `ProjectState` в `src/agentic_design_group/core/state.py`.
   - Хранение графа знаний, открытых вопросов, лога решений и истории реплик пользователя (`user_inputs`).
4. **База данных:**
   - PostgreSQL: `ProjectRepository` (`src/agentic_design_group/db/repository.py`) на синхронном пуле `psycopg_pool`; снапшот сохраняется после каждого раунда.
   - Схема `db/schema.sql` применяется командой `agentic-design-init-db`.
   - `pgvector`/RAG запланированы, но кодом пока не используются.
5. **Интерфейс:**
   - Streamlit-приложение в `src/agentic_design_group/ui/app.py` (чистая логика — `ui/logic.py`, фабрики ресурсов — `ui/resources.py`).

## Правила взаимодействия
- При добавлении новых агентов следуйте ролевой модели "Конструктивного конфликта".
- Инструменты MCP описаны в `src/agentic_design_group/tools/registry.py` и `tools/loader.py`; к рассуждениям агентов они пока не подключены (запланировано).

### Язык общения
- Русский
- Все документы, планы, отчёты, комментарии в коде — на русском языке.

### Стиль кода
- PEP 8 → `ruff check .`
- Типизация обязательна для всего проекта → `mypy` (пакет задан в `[tool.mypy]`)
- Docstrings — строго **numpy-style**

> [!IMPORTANT]
> После каждого серьёзного исправления или добавления фичи **ОБЯЗАТЕЛЬНО** запускай:
> 1. `ruff check .` — линтинг.
> 2. `ruff format --check .` — форматирование.
> 3. `mypy` — проверка типов.
> 4. `pytest` — запуск тестов (покрытие не ниже 80%).


## Тесты

- `pytest` + `pytest-asyncio` (`asyncio_mode = "auto"`).
- Общие фикстуры — `tests/conftest.py`, фейковый LLM-клиент — `tests/fakes.py`.
- Покрытие собирается по умолчанию (`--cov=agentic_design_group`, порог 80%); тесты с PostgreSQL помечены `db` и требуют `TEST_POSTGRES_URL`.

## Запуск тестов и запуск для отладки

Всегда активируй окружение перед запуском любых скриптов, команд, тестов:

```bash
source .venv/bin/activate
```
