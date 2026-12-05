# План устранения замечаний код-ревью — Agentic Design Group

> **Для исполнителя:** выполнять умением `superpowers:subagent-driven-development`:
> свежий субагент-исполнитель на каждую задачу, после каждой — ревью (соответствие плану + качество),
> в конце — ревью всей ветки. Каждая задача — TDD (сначала падающий тест), отдельный коммит.
> Перед кодом, использующим API LangGraph / LangChain / Streamlit / psycopg_pool, субагент обязан
> сверить API через Context7 (версии в окружении: langgraph 1.2.x, langchain-core 1.9.x,
> langchain-openai, pydantic 2.14, psycopg 3.3, streamlit ≥1.35).

**Цель:** устранить все Critical/Important/Suggestions из ревью, привести README в соответствие с кодом.

**Принятые решения (согласованы с пользователем):**
1. Граф: **«один запуск = один раунд»**. `wait_user_node` и `interrupt_before` удаляются, чекпоинтер не используется; состояние между раундами — в `project_snapshots`.
2. Дискуссия: **двухфазный раунд** — анализ (4 агента параллельно) → критика (4 агента параллельно, видят отчёты фазы анализа) → синтез. Фаза критики отключается `DEBATE_ENABLED=false`.
3. Раскладка: **`src/agentic_design_group/{agents,core,db,graph,tools,ui}`**, пакет `mcp` → `tools`.
4. RAG/pgvector — **вне скоупа**; схема остаётся, README помечает RAG как запланированный.
5. БД: **синхронный `psycopg_pool.ConnectionPool` + `ProjectRepository`**, пул через `st.cache_resource`.
6. UI: **отдельный ввод на каждый открытый вопрос** (radio по `options` + свободный текст + «пропустить»), общее поле — для идеи/комментариев.

**Дополнительные решения (приняты планировщиком):**
- Python `>=3.12` (как в README), `target-version = "py312"`.
- Повторы — встроенные `ChatOpenAI(max_retries=..., timeout=...)` (SDK openai повторяет только 408/409/429/5xx/сетевые ошибки). Самописный `invoke_llm_with_retry`, `LLM_DELAY`, `FIX_JSON_PROMPT` и ручной парсинг JSON удаляются. Ограничение параллелизма — `asyncio.Semaphore(LLM_MAX_CONCURRENCY)`.
- Структурированный вывод — `with_structured_output(Schema, method=LLM_STRUCTURED_METHOD, include_raw=True)`, по умолчанию `json_schema`, запасной вариант `function_calling`. LLM-схемы совместимы со strict JSON Schema: **никаких `dict[str, X]` и `dict` произвольной формы**.
- ID вопросов, timestamps решений, версии блоков — назначает код, не LLM.
- Счётчик `clarification_round` увеличивается только при успешном синтезе.
- История диалога хранится как `user_inputs: list[UserInput]` (сериализуемо, попадает в снапшот), ответы агентов в историю не пишутся. В промпт — последние `HISTORY_MAX_MESSAGES` записей.
- Документы не пишутся на диск; только `state.generated_docs` + кнопка скачивания. `docs/generated/` удаляется из git и добавляется в `.gitignore`.
- Инициализация схемы — CLI `agentic-design-init-db` (`[project.scripts]`).

**Вне скоупа:** RAG, подключение MCP-инструментов к агентам, LangGraph-чекпоинтер, аутентификация.

---

## Целевая структура файлов

```text
src/agentic_design_group/
  __init__.py
  logging_setup.py        # configure_logging() — вызывается только из ui/app.py и CLI
  core/config.py          # AppConfig + get_config() (lru_cache)
  core/schemas.py         # LLM-схемы: KnowledgeGraphUpdate, QuestionDraft, DecisionDraft, AgentOutput, SynthesisOutput
  core/state.py           # ContentBlock, KnowledgeGraph, OpenQuestion, DecisionLogEntry, UserInput, AgentReport, ProjectState, reset_or_extend
  core/merge.py           # чистые функции слияния результатов синтеза в состояние
  agents/llm.py           # LLMResult, LLMClient (Protocol), OpenRouterClient, extract_tokens, strip_think
  agents/prompts.py       # системные промпты ролей (анализ/критика), синтез, docgen
  agents/context.py       # build_agent_messages / build_synthesis_messages / build_docgen_messages
  graph/nodes.py          # make_nodes(client, config) -> Nodes
  graph/routing.py        # route_after_synthesis, route_after_analysis
  graph/builder.py        # build_graph(client, config=None)
  db/schema.sql
  db/repository.py        # ProjectRepository(pool), create_pool(url)
  db/cli.py               # init_db() — entrypoint agentic-design-init-db
  tools/registry.py, tools/loader.py   # бывший mcp/
  ui/logic.py             # чистые функции UI (ответы на вопросы, подготовка входа раунда)
  ui/app.py
tests/
  conftest.py, fakes.py (FakeLLMClient)
  test_config.py, test_state.py, test_merge.py, test_llm.py, test_context.py,
  test_graph.py, test_repository.py, test_ui_logic.py, test_app_smoke.py, test_tools.py
```

---

## Задачи

### Задача 0. Изолированное окружение и базовая линия
- Умение `superpowers:using-git-worktrees`: ветка `fix/code-review-remediation` в `.worktrees/` (уже в `.gitignore`).
- `virtualenv .venv && . ./.venv/bin/activate && pip install -e '.[dev]'`.
- Зафиксировать базовую линию: `pytest` (ожидаемо: падает `scratch/test_db.py`), `ruff check .`, `mypy .`.
- Изменённый `docs/generated/PRD.md` в основном дереве не трогать (локальные изменения пользователя).

### Задача 1. src-раскладка, переименование `mcp` → `tools`, конфигурация инструментов
**Файлы:** `git mv` всех пакетов в `src/agentic_design_group/`, `mcp/` → `tools/`; `pyproject.toml`; `.gitignore`; удалить `scratch/`; `git rm --cached -r docs/generated`.
- Все импорты → абсолютные `agentic_design_group.*`.
- `pyproject.toml`:
  - `requires-python = ">=3.12"`; зависимости: добавить `psycopg-pool>=3.2`, `langchain-openai`, убрать `requests`, `langgraph-checkpoint-postgres`; dev: добавить `pytest-cov`.
  - `[tool.setuptools.packages.find] where = ["src"]`, `[tool.setuptools.package-data] "agentic_design_group.db" = ["schema.sql"]`.
  - `[project.scripts] agentic-design-init-db = "agentic_design_group.db.cli:main"` (реализация в задаче 7; до неё — заглушка не создавать, добавить entrypoint в задаче 7).
  - `[tool.ruff] line-length = 88, target-version = "py312", src = ["src", "tests"]`; `[tool.ruff.lint] select = ["E","F","I","B","C90","ASYNC"]`, `ignore = ["E501"]`; `isort.known-first-party = ["agentic_design_group"]`.
  - `[tool.mypy] python_version = "3.12", strict = true, mypy_path = "src", packages = ["agentic_design_group"]`; override для `agentic_design_group.ui.app`: `disallow_untyped_calls = false`.
  - `[tool.pytest.ini_options] testpaths = ["tests"], asyncio_mode = "auto", asyncio_default_fixture_loop_scope = "function", addopts = "--cov=agentic_design_group --cov-report=term-missing --cov-fail-under=80"`, markers `db`.
  - `[tool.coverage.run] omit = ["*/ui/app.py"]`.
- `.gitignore`: добавить `docs/generated/`, `.coverage`.
- **Тест** `tests/test_tools.py`: `import mcp; assert "agentic_design_group" not in mcp.__file__`; `from agentic_design_group.tools.loader import get_mcp_tools` импортируется; `get_mcp_tools(["unknown"]) == []`.
- `tools/loader.py`: `print` → `logger.warning`, тип возврата `list[BaseTool]`.
- Прочие тесты временно переносятся как есть (с новыми импортами). Порог покрытия в этой задаче можно запускать с `--no-cov`; включается полностью в задаче 10.

### Задача 2. Ленивая конфигурация
**Файлы:** `core/config.py`, `tests/test_config.py`, `tests/conftest.py`.
- `AppConfig(BaseSettings)` — поля: `OPENROUTER_API_KEY: SecretStr = SecretStr("")`, `OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"`, `DEFAULT_LLM_MODEL`, `PM_LLM_MODEL`, `POSTGRES_URL`, `EMBEDDING_SERVICE_URL` (оставить, помечено как зарезервированное для RAG), `LLM_MAX_RETRIES: int = 3`, `LLM_TIMEOUT: float = 120.0`, `LLM_MAX_CONCURRENCY: int = 4`, `LLM_TEMPERATURE: float = 0.3`, `LLM_DEFAULT_MAX_TOKENS = 8192`, `LLM_FINAL_MAX_TOKENS = 16384`, `LLM_STRUCTURED_METHOD: Literal["json_schema","function_calling"] = "json_schema"`, `DEBATE_ENABLED: bool = True`, `MAX_ROUNDS: int = 5`, `TOKEN_BUDGET: int = 500_000`, `HISTORY_MAX_MESSAGES: int = 10`. Удалить `LLM_DELAY` и валидатор ключа.
- `get_config() -> AppConfig` с `@lru_cache(maxsize=1)`; модульного `Config` нет.
- `AppConfig.require_api_key() -> str`: бросает `ValueError("OPENROUTER_API_KEY must be set")` при пустом значении или `your_api_key_here`.
- `conftest.py`: autouse-фикстура `get_config.cache_clear()` до/после теста.
- **Тесты:** импорт пакета без ключа не падает; `require_api_key` бросает при пустом/заглушке; переменные окружения переопределяют значения (`monkeypatch.setenv`); `DEBATE_ENABLED=false` → `False`.

### Задача 3. Модели состояния, LLM-схемы и слияние
**Файлы:** `core/schemas.py`, `core/state.py`, `core/merge.py`, `tests/test_state.py`, `tests/test_merge.py`.
- `core/schemas.py` (только strict-совместимые типы):
  - `BlockName = Literal["business_goals","user_stories","technical_stack","api_specifications","non_functional_requirements","security_requirements"]`.
  - `BlockDraft(text: str, items: list[str])`.
  - `KnowledgeGraphUpdate` — 6 полей `BlockDraft | None = None`.
  - `QuestionDraft(question: str, options: list[str])`.
  - `DecisionDraft(decision: str, reason: str, agreed_by: list[AgentRole], dissented_by: list[AgentRole])`.
  - `AgentOutput(analysis: str, knowledge_updates: KnowledgeGraphUpdate, new_questions: list[QuestionDraft], concerns: list[str])` — без `role` (роль знает код).
  - `SynthesisOutput(knowledge_updates: KnowledgeGraphUpdate, new_questions: list[QuestionDraft], decisions: list[DecisionDraft], ready_for_docgen: bool, summary: str)`.
- `core/state.py`:
  - `reset_or_extend(left: list[T], right: list[T] | None) -> list[T]` — `None` → `[]`, иначе `left + right`; docstring одна строка, черновые комментарии удалить.
  - `ContentBlock(text, items: list[str], status, last_edited_by: AgentRole | None, version)`; `field_validator("items", mode="before")` конвертирует `dict` → `json.dumps(..., ensure_ascii=False)` (совместимость со старыми снапшотами).
  - `OpenQuestion(id, question, options, asked_by, status, user_answer)` — без изменений.
  - `DecisionLogEntry` — без изменений.
  - `UserInput(round: int, text: str)`.
  - `AgentReport(role: AgentRole, phase: Literal["analysis","critique"], output: AgentOutput | None = None, error: str | None = None, tokens: int = 0)`.
  - `ProjectState`: `project_id, title, version, current_phase, clarification_round, knowledge_graph, open_questions, decision_log, user_inputs: list[UserInput]`, `analysis_reports: Annotated[list[AgentReport], reset_or_extend]`, `critique_reports: Annotated[list[AgentReport], reset_or_extend]`, `total_tokens_used: Annotated[int, operator.add] = 0`, `last_error: str | None = None`, `ready_for_docgen: bool = False`, `generated_docs: dict[str, str]`. Удалить `messages`, `agent_outputs`, `MAX_CLARIFICATION_ROUNDS`, `TOKEN_BUDGET`. `model_config = ConfigDict(extra="ignore")`.
- `core/merge.py` (чистые функции, `now: datetime` и `new_id: Callable[[], str]` инъектируются для тестов):
  - `apply_knowledge_updates(kg, update, editor: AgentRole) -> KnowledgeGraph` — заменяет только не-`None` блоки, `version += 1`, `last_edited_by = editor`, `status = "discussed"`.
  - `merge_questions(existing, drafts, asked_by, new_id) -> list[OpenQuestion]` — сохраняет все существующие; добавляет черновики с `id=f"Q-{new_id()}"`, пропуская дубликаты (сравнение `casefold().strip()` по `question` среди `waiting_user`).
  - `append_decisions(log, drafts, now) -> list[DecisionLogEntry]` — timestamp ISO 8601 UTC.
- **Тесты:** reducer (`None` сброс, конкатенация); загрузка legacy-снапшота (JSON со старыми полями `messages`/`MAX_CLARIFICATION_ROUNDS`, `items` со словарями) валидируется; `apply_knowledge_updates` не трогает `None`-блоки и инкрементирует версию; `merge_questions` даёт уникальные ID и не дублирует; JSON Schema `AgentOutput`/`SynthesisOutput` не содержит `additionalProperties`-словарей (проверить `model_json_schema()` рекурсивно: нет `"additionalProperties": {...}` с непустой схемой).

### Задача 4. LLM-клиент
**Файлы:** `agents/llm.py`, `tests/fakes.py`, `tests/test_llm.py`.
- `LLMTier = Literal["pm", "agent"]`.
- `@dataclass(frozen=True) class LLMResult(Generic[T]): value: T; tokens: int`.
- `class LLMClient(Protocol)`:
  - `async def structured(self, tier: LLMTier, schema: type[T], messages: Sequence[BaseMessage]) -> LLMResult[T]`
  - `async def text(self, tier: LLMTier, messages: Sequence[BaseMessage], max_tokens: int | None = None) -> LLMResult[str]`
- `OpenRouterClient(config: AppConfig)`: в `__init__` вызывает `config.require_api_key()`; `ChatOpenAI(model=..., api_key=..., base_url=config.OPENROUTER_BASE_URL, temperature, max_tokens, max_retries=config.LLM_MAX_RETRIES, timeout=config.LLM_TIMEOUT, default_headers=...)`; модели кэшируются по `(tier, max_tokens)`; все вызовы под `asyncio.Semaphore(config.LLM_MAX_CONCURRENCY)`.
  - `structured`: `with_structured_output(schema, method=config.LLM_STRUCTURED_METHOD, include_raw=True)`; если `parsing_error` или `parsed is None` → `raise LLMOutputError(str(err))`; tokens из `raw.usage_metadata["total_tokens"]` (0 если нет).
  - `text`: `ainvoke`, результат `strip_think(content)`; рассуждения логируются на `DEBUG`, без warning при отсутствии.
- Функции `extract_tokens(msg: BaseMessage) -> int`, `strip_think(text: str) -> str`.
- `tests/fakes.py`: `FakeLLMClient` — скриптуемый: `responses: dict[tuple[str, type], Callable[[Sequence[BaseMessage]], Any]]`, либо исключение; записывает все вызовы (`calls: list[Call(tier, schema, messages)]`) для проверки содержимого промптов; `tokens_per_call` по умолчанию 100.
- **Тесты:** `strip_think` (с блоком/без/несколько); `extract_tokens` (с/без `usage_metadata`); `OpenRouterClient` без ключа бросает `ValueError`; семафор ограничивает параллелизм (подменить `_model()` на фейковую модель с `asyncio.sleep` и счётчиком одновременных вызовов); `LLMOutputError` при `parsing_error`.

### Задача 5. Промпты и построение контекста
**Файлы:** `agents/prompts.py`, `agents/context.py`, `tests/test_context.py`.
- `prompts.py`: удалить `AGENT_OUTPUT_SCHEMA`, `SYNTHESIS_SCHEMA`, `FIX_JSON_PROMPT` (формат задаёт structured output). Оставить ролевые системные тексты `ROLE_PROMPTS: dict[AgentRole, str]` (существующие правила ролей сохранить) и шаблоны `ANALYSIS_TASK`, `CRITIQUE_TASK` (прочитай отчёты коллег, оспорь/поддержи, верни уточнённый вывод), `SYNTHESIS_PROMPT` (явно: `ready_for_docgen=true` только если бизнес-цели и user stories подтверждены и нет блокирующих вопросов), `DOC_GEN_PROMPT` (без изменений по смыслу).
- `context.py`:
  - `project_snapshot_json(state) -> str` — `knowledge_graph`, открытые и отвеченные вопросы, последние 20 записей `decision_log`; **без** `generated_docs`, отчётов, `user_inputs`.
  - `build_agent_messages(state, role, phase, peer_reports: list[AgentReport], history_limit: int) -> list[BaseMessage]` — `SystemMessage(ROLE_PROMPTS[role] + снапшот)`, затем последние `history_limit` `user_inputs` как `HumanMessage`, затем `HumanMessage(ANALYSIS_TASK | CRITIQUE_TASK + JSON отчётов коллег без собственного)`.
  - `build_synthesis_messages(state, reports) -> list[BaseMessage]`, `build_docgen_messages(state) -> list[BaseMessage]`.
- **Тесты:** фаза `analysis` не содержит отчётов коллег; фаза `critique` содержит отчёты трёх других ролей и не содержит собственного; история обрезается до лимита; `generated_docs` не попадает в промпт; ответы на вопросы (`user_answer`) попадают в снапшот.

### Задача 6. Граф: узлы, маршрутизация, сборка
**Файлы:** `graph/nodes.py`, `graph/routing.py`, `graph/builder.py`, `tests/test_graph.py`.
- Топология (`build_graph(client: LLMClient, config: AppConfig | None = None) -> CompiledStateGraph`, без чекпоинтера и прерываний):
  ```
  START → start_round → [analyze_pm, analyze_architect, analyze_ux, analyze_qa]
        → (join) analysis_done ──route_after_analysis──► [critique_* ×4] → (join) synthesize
                                                    └──► synthesize   (DEBATE_ENABLED=false)
  synthesize ──route_after_synthesis──► doc_gen | timeout | END
  timeout → doc_gen → END
  ```
  Fan-in — `add_edge([...4 узла...], "<join>")` (сверить семантику ожидания всех узлов через Context7). Fan-out критики — conditional edge, возвращающий список имён узлов.
- `make_nodes(client, config)` возвращает узлы-замыкания (без глобального состояния, без `logging.basicConfig`):
  - `start_round`: `{"analysis_reports": None, "critique_reports": None, "last_error": None, "ready_for_docgen": False, "current_phase": "clarification"}`.
  - `make_agent_node(role, phase)`: строит сообщения через `build_agent_messages` (peer_reports = `state.analysis_reports` для критики), вызывает `client.structured(tier, AgentOutput, ...)`; при любом исключении → `AgentReport(error=...)`; возвращает `{f"{phase}_reports": [report], "total_tokens_used": tokens}`.
  - `synthesize`: берёт `critique_reports` (если дебаты включены) иначе `analysis_reports`; только отчёты с `output`. Если успешных отчётов нет → `{"last_error": "Все агенты завершились с ошибкой: ..."}`. Иначе `client.structured("pm", SynthesisOutput, ...)`; при исключении → `{"last_error": ...}` (раунд не засчитывается). При успехе: `apply_knowledge_updates`, `merge_questions` (asked_by="PM"), `append_decisions`, `clarification_round + 1`, `ready_for_docgen`, `total_tokens_used`.
  - `timeout`: `{"current_phase": "timeout"}`.
  - `doc_gen`: `client.text("pm", build_docgen_messages(state), max_tokens=config.LLM_FINAL_MAX_TOKENS)`; при ошибке — fallback-документ из JSON графа знаний и `last_error`; возвращает `{"generated_docs": {"PRD.md": md}, "current_phase": "completed", "total_tokens_used": ...}`. **Не пишет на диск.**
- `routing.py`:
  - `route_after_analysis(state, config) -> list[str] | Literal["synthesize"]`.
  - `route_after_synthesis(state, config) -> Literal["doc_gen","timeout","await_user"]` в порядке: `last_error` → `"await_user"`; `total_tokens_used >= TOKEN_BUDGET` или `clarification_round >= MAX_ROUNDS` → `"timeout"`; `ready_for_docgen` и нет вопросов `waiting_user` → `"doc_gen"`; иначе `"await_user"`. `"await_user"` маппится на `END`.
- **Тесты (FakeLLMClient, `ainvoke`, проверка итогового состояния):**
  1. Нормальный раунд с вопросами → END, `clarification_round == 1`, вопросы с уникальными `Q-*` ID, `current_phase == "clarification"`, `generated_docs` пуст.
  2. Критика получает отчёты коллег (проверка `FakeLLMClient.calls`: 8 агентских вызовов при дебатах, в промптах критики есть анализ других ролей).
  3. `DEBATE_ENABLED=False` → 4 агентских вызова, синтез по отчётам анализа.
  4. Ошибка синтеза → END, `last_error` задан, `clarification_round` не изменился, `doc_gen` не вызывался (**регрессия Critical #2**).
  5. Все агенты упали → синтез не вызывается, `last_error`.
  6. Один агент упал → синтез вызывается с 3 отчётами.
  7. `ready_for_docgen=True` без открытых вопросов → `completed`, `generated_docs["PRD.md"]`, нет записи на диск (`tmp_path` + `monkeypatch.chdir`, каталог пуст).
  8. `ready_for_docgen=True`, но есть `waiting_user` → END.
  9. `clarification_round` достигает `MAX_ROUNDS` → `timeout` → `completed`.
  10. `TOKEN_BUDGET` исчерпан → `timeout`.
  11. `total_tokens_used` суммируется по всем вызовам раунда и добавляется к входному значению.
  12. Повторный запуск с выходным состоянием первого: отчёты сброшены, знания и вопросы сохранены.
  13. Ошибка `doc_gen` → fallback-документ, `completed`, `last_error`.

### Задача 7. Слой БД
**Файлы:** `db/repository.py`, `db/cli.py`, удалить `db/client.py`, `pyproject.toml` (entrypoint), `tests/test_repository.py`.
- `create_pool(url: str) -> ConnectionPool` (`min_size=0, max_size=5, timeout=10, open=True`).
- `class ProjectRepository(pool)`: `ensure_schema()` (читает `schema.sql` через `importlib.resources`), `save(state: ProjectState) -> None` (upsert `projects` + insert snapshot `model_dump_json()` — **включая `user_inputs`**, исключая `analysis_reports`/`critique_reports`; одна транзакция `with conn.transaction()`), `list_projects() -> list[ProjectSummary]` (dataclass), `load_latest(project_id) -> ProjectState | None`, `delete(project_id) -> None` (только `DELETE FROM projects`, каскад сделает остальное).
- `db/cli.py: main() -> None` — `configure_logging()`, `create_pool(get_config().POSTGRES_URL)`, `ensure_schema()`, лог результата.
- `print` → `logging`.
- **Тесты** (`@pytest.mark.db`, skip без `TEST_POSTGRES_URL`): schema идемпотентна (2 вызова); save→load round-trip с `user_inputs`; `list_projects` сортировка по `updated_at`; `delete` каскадно удаляет снапшоты. Без БД: тест, что `save` формирует JSON без отчётов (через фейковый pool/connection с записью `execute`-вызовов).

### Задача 8. UI
**Файлы:** `ui/logic.py`, `ui/app.py`, `logging_setup.py`, `tests/test_ui_logic.py`, `tests/test_app_smoke.py`.
- `ui/logic.py` (чистые функции, работают с копией состояния):
  - `@dataclass Answer(question_id: str, text: str, skipped: bool)`.
  - `apply_answers(state, answers: list[Answer]) -> ProjectState` — непустой ответ → `answered` + `user_answer`; `skipped` → `skipped`; остальные остаются `waiting_user`; исходный объект не мутируется (`model_copy(deep=True)`).
  - `prepare_round_input(state, comment: str, answers) -> ProjectState` — `apply_answers` + добавление `UserInput(round=state.clarification_round, text=comment)` если комментарий не пуст.
  - `can_start_round(state, comment, answers) -> bool` — первый раунд требует непустой комментарий; далее — хотя бы один ответ/пропуск или комментарий; в фазах `completed` нельзя.
- `ui/app.py`:
  - `configure_logging()` один раз; `@st.cache_resource` для `create_pool` → `ProjectRepository`, `OpenRouterClient(get_config())`, `build_graph(client)`; ошибки конфигурации (нет ключа) и недоступность БД показываются через `st.error`, приложение не падает (без БД работает без сохранения).
  - Ввод: для каждого вопроса `waiting_user` — `st.radio(options + ["Свой вариант"])`, `st.text_input`, `st.checkbox("Пропустить")` с ключами по `q.id`; общее `st.text_area` для идеи/комментария.
  - Запуск раунда: `round_input = prepare_round_input(...)` → `repo.save(round_input)` → `asyncio.run(run_round(graph, round_input))`, где `run_round` использует `graph.astream(input, stream_mode=["updates", "values"])`, обновляет статус по `updates` и возвращает **последний `values`** → `ProjectState.model_validate(...)` → `repo.save` → `session_state` → `st.rerun()`. `session_state` меняется только после успеха.
  - `last_error` отображается `st.error` с кнопкой «Повторить раунд» (запуск с тем же состоянием без нового ввода).
  - Отображение всех 6 блоков графа знаний, отчётов последнего раунда (концерны, ошибки агентов), лога решений, токенов/бюджета.
  - Импорты только на верхнем уровне; `st.text_input` названия проекта без лишнего if.
- **Тесты:** `apply_answers` (ответ/пропуск/без ответа, неизменность исходного объекта); `prepare_round_input`; `can_start_round`; smoke `streamlit.testing.v1.AppTest.from_file(...)` с `monkeypatch` фабрик ресурсов (фейковый repo, `FakeLLMClient`) — приложение рендерится без исключений, при `ProjectRepository`, бросающем ошибку, показывается `st.error` (сверить API `AppTest` через Context7; если monkeypatch фабрик в AppTest невозможен — фабрики читать из модуля `ui/resources.py`, который тест подменяет через `sys.modules`).

### Задача 9. Документация и конфиги окружения
**Файлы:** `README.md`, `.env.example`.
- `.env.example`: убрать `192.168.2.3` → `http://localhost:8002/embed`; добавить все новые переменные из задачи 2; убрать `LLM_DELAY`.
- README:
  - Граф: описать двухфазный раунд и модель «один запуск = один раунд»; убрать Wait User Node/Redis.
  - Отметить RAG/pgvector как запланированный (аналогично блоку MCP); MCP-путь `src/agentic_design_group/tools/loader.py`.
  - Требования: Python 3.12+, PostgreSQL 15+ с pgvector; Redis удалить.
  - Установка: `virtualenv .venv && . ./.venv/bin/activate && pip install -e '.[dev]'`; упоминание `uv` удалить; шаг `agentic-design-init-db`.
  - Запуск: `streamlit run src/agentic_design_group/ui/app.py`.
  - Таблица конфигурации — синхронизировать с `AppConfig`.
  - Структура проекта — новая раскладка с `tests/`.
  - Контроль качества: `ruff check .`, `ruff format --check .`, `mypy`, `pytest` (с покрытием ≥80%).

### Задача 10. Финальная верификация и ревью ветки
- `ruff check --fix . && ruff format .`, затем `ruff check .` — 0 замечаний; `ruff format --check .` чисто.
- `mypy` — 0 ошибок (strict).
- `pytest` — всё зелёное, покрытие ≥80% (без `ui/app.py`); при наличии локальной PostgreSQL дополнительно `TEST_POSTGRES_URL=... pytest -m db`.
- Проверить на чистой копии без `.env`: `git stash -u`-независимо — `git archive HEAD | tar -x -C /tmp/kilo/clean && cd /tmp/kilo/clean && pip install -e '.[dev]' && pytest` проходит.
- Ручной smoke (если есть ключ): `streamlit run ...`, один раунд с идеей, ответы на вопросы, второй раунд, сохранение/загрузка/удаление проекта.
- Финальное ревью всей ветки (умение `requesting-code-review`) против списка замечаний из ревью: каждое Critical/Important/Suggestion помечено как закрытое или явно вне скоупа (RAG, MCP в агентах).
- Слияние/push — только после подтверждения пользователя (`finishing-a-development-branch`).

---

## Соответствие замечаниям ревью

| Замечание | Задача |
|---|---|
| C1 UI теряет историю / `result.update` | 3 (`user_inputs`), 8 (`values`) |
| C2 ошибка синтеза → doc_gen | 6 (routing, тест 4) |
| C3 агенты не видят друг друга | 5, 6 (фаза критики) |
| interrupt без чекпоинтера | 6 (удаление wait_user/interrupt) |
| граф знаний заменяется целиком, ID `Q-uuid` | 3 (merge), 6 |
| ретраи на любые ошибки, `LLM_DELAY` | 4 |
| тройной ручной парсинг JSON | 3, 4 (structured output) |
| рост промпта, токены не считаются | 3, 5, 6 |
| `docs/generated` общий и в git | 1, 6 |
| один ответ на все вопросы | 8 |
| утечка пулов | 7, 8 |
| зависимости | 1 |
| конфликт `mcp` | 1 |
| `Config` при импорте | 2 |
| тесты/конфиги инструментов | 1, 10 |
| `setup_database` не вызывается, RAG | 7, 9 (RAG вне скоупа) |
| Suggestions (reducer-комментарии, basicConfig/print, `<think>`, каскад, блокирующий open, UI-импорты, 3 из 6 блоков, `.env.example`, README, `scratch/`, типизация) | 1–9 |

## Риски
- **Strict JSON Schema у Gemini через OpenRouter:** если `json_schema` не поддерживается моделью — переключить `LLM_STRUCTURED_METHOD=function_calling`; тесты схемы (задача 3) гарантируют совместимость.
- **Стоимость:** дебаты удваивают агентские вызовы (9 вызовов/раунд против 5) — смягчается `DEBATE_ENABLED` и `TOKEN_BUDGET`.
- **Старые снапшоты:** покрыты валидатором `items` и `extra="ignore"`; старые `messages` в снапшотах отсутствовали (исключались), потерь нет.
- **Семантика join в LangGraph 1.2:** проверить через Context7 и тест 2/6, что `synthesize` выполняется ровно один раз после всех агентов.
