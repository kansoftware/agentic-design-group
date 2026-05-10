@./skills/using-superpowers/SKILL.md
@./skills/using-superpowers/references/gemini-tools.md

# Проект: Agentic Design Group (MVP)

Этот файл содержит контекст для работы AI-ассистента (Antigravity) в данном репозитории.

## Реализованная архитектура (MVP)

Проект представляет собой LangGraph-приложение для автоматизированного сбора и анализа требований.

### Основные компоненты:
1. **LangGraph Workflow:** 
   - Паттерн: Fan-Out/Fan-In для параллельной работы агентов.
   - Узлы: `input`, `pm_node`, `arch_node`, `ux_node`, `qa_node`, `synthesize`, `wait_user`.
2. **Агенты (OpenRouter/Gemini):**
   - **PM (google/gemini-3.1-pro-preview):** Синтез и финальные решения.
   - **Flash-агенты (google/gemini-3-flash-preview):** Architect, UX, QA.
3. **Состояние (State):**
   - Единая Pydantic-модель `ProjectState` в `core/state.py`.
   - Хранение графа знаний, лога решений и истории сообщений.
4. **База данных:**
   - PostgreSQL + `pgvector` для семантического поиска по истории обсуждений.
   - Схема инициализируется через `db/schema.sql`.
5. **Интерфейс:**
   - Streamlit-приложение в `ui/app.py`.

## Правила взаимодействия
- При добавлении новых агентов следуйте ролевой модели "Конструктивного конфликта".
- Используйте MCP-серверы из `mcp/registry.py` для расширения возможностей агентов.

### Язык общения
- Русский
- Все документы, планы, отчёты, комментарии в коде — на русском языке.

### Стиль кода
- PEP 8 → `ruff check .`
- Типизация обязательна для всего проекта → `mypy .`
- Docstrings — строго **numpy-style**

> [!IMPORTANT]
> После каждого серьёзного исправления или добавления фичи **ОБЯЗАТЕЛЬНО** запускай:
> 1. `ruff check .` — линтинг.
> 2. `mypy .` — проверка типов.
> 3. `pytest` — запуск тестов.


## Тесты

- `pytest` + `pytest-asyncio` + `pytest-mock`.
- Фикстуры в `tests/fixtures/`.
- Покрытие: `pytest --cov=apps`.

## Запуск тестов и запуск для отладки

Всегда активируй окружение перед запуском любых скриптов, команд, тестов:

```bash
source .venv/bin/activate
```
