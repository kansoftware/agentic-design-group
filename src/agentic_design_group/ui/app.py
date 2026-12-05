"""Streamlit-приложение Agentic Design Group.

Запуск: ``streamlit run src/agentic_design_group/ui/app.py``.
Ресурсы (репозиторий, граф) берутся через модуль ``resources``, чтобы их можно
было подменить в тестах. Вся чистая логика находится в ``ui/logic.py``.
"""

import asyncio
import logging
import uuid

import streamlit as st
from psycopg.errors import UndefinedTable

from agentic_design_group.agents.llm import LLMClient
from agentic_design_group.core.config import get_config
from agentic_design_group.core.state import AgentReport, KnowledgeGraph, ProjectState
from agentic_design_group.db.repository import ProjectRepository
from agentic_design_group.logging_setup import configure_logging
from agentic_design_group.ui import resources
from agentic_design_group.ui.logic import (
    BLOCK_LABELS,
    CUSTOM_OPTION,
    Answer,
    RoundGraph,
    budget_fraction,
    can_start_round,
    collect_answer,
    describe_node,
    prepare_round_input,
    run_round,
)

logger = logging.getLogger(__name__)

STATE_KEY = "project_state"
DB_ERROR_KEY = "db_error"


def new_state() -> ProjectState:
    """Пустой проект с новым идентификатором (в БД id - UUID)."""
    return ProjectState(project_id=str(uuid.uuid4()), title="Новый проект")


def current_state() -> ProjectState:
    """Состояние проекта из сессии (создаётся при первом обращении)."""
    if STATE_KEY not in st.session_state:
        st.session_state[STATE_KEY] = new_state()
    state: ProjectState = st.session_state[STATE_KEY]
    return state


def connect_repository() -> ProjectRepository | None:
    """Возвращает репозиторий или ``None``, если БД недоступна.

    Ошибка запоминается в сессии: иначе каждый rerun ждал бы тайм-аут пула.
    Повторное подключение - по кнопке в боковой панели.
    """
    if st.session_state.get(DB_ERROR_KEY) is not None:
        return None
    try:
        return resources.get_repository()
    except Exception as error:  # noqa: BLE001 - любая ошибка БД не валит страницу
        logger.warning("База данных недоступна", exc_info=True)
        st.session_state[DB_ERROR_KEY] = f"{type(error).__name__}: {error}"
        return None


def connect_graph() -> tuple[RoundGraph | None, str | None]:
    """Возвращает граф раунда или текст ошибки (например, не задан ключ API)."""
    try:
        return resources.get_graph(), None
    except Exception as error:  # noqa: BLE001 - ошибка конфигурации не валит страницу
        logger.warning("Граф раунда недоступен", exc_info=True)
        return None, f"{type(error).__name__}: {error}"


def connect_client() -> LLMClient | None:
    """LLM-клиент для освобождения ресурсов после раунда (или ``None``)."""
    try:
        return resources.get_client()
    except Exception:  # noqa: BLE001 - без клиента граф всё равно недоступен
        return None


def save_state(repository: ProjectRepository | None, state: ProjectState) -> bool:
    """Сохраняет состояние, показывая ошибку; без БД ничего не делает."""
    if repository is None:
        return False
    try:
        repository.save(state)
    except Exception as error:  # noqa: BLE001 - сбой записи не должен ронять UI
        logger.warning("Не удалось сохранить проект", exc_info=True)
        st.error(f"Ошибка сохранения проекта: {error}")
        return False
    return True


def render_sidebar(repository: ProjectRepository | None) -> None:
    """Боковая панель: статус, токены и управление проектом."""
    state = current_state()
    config = get_config()
    with st.sidebar:
        st.header("Статус проекта")
        st.info(f"Фаза: {state.current_phase}")
        st.info(f"Раунд обсуждения: {state.clarification_round}")
        st.metric(
            "Использовано токенов",
            f"{state.total_tokens_used} / {config.TOKEN_BUDGET}",
        )
        st.progress(budget_fraction(state.total_tokens_used, config.TOKEN_BUDGET))

        st.divider()
        st.header("Управление проектом")
        # Ключ зависит от проекта: при загрузке другого проекта поле обновится.
        # Осознанное исключение из правила «состояние меняется после успеха
        # раунда»: правка названия применяется сразу, в БД попадает позже.
        # execute_round сохраняет вход раунда (с новым названием) до запуска;
        # если раунд упал до этого сохранения, название живёт только в сессии
        # до следующего сохранения. При повторе раунда вход не сохраняется
        # повторно, поэтому правки названия остаются в сессии, пока не будет
        # сохранён результат раунда.
        state.title = st.text_input(
            "Название проекта", value=state.title, key=f"title_{state.project_id}"
        )

        if st.button("🆕 Новый проект"):
            st.session_state[STATE_KEY] = new_state()
            st.rerun()

        if repository is None:
            render_db_unavailable()
        else:
            render_project_storage(repository, state)


def render_db_unavailable() -> None:
    """Предупреждение о работе без БД и кнопка повторного подключения."""
    error = st.session_state.get(DB_ERROR_KEY)
    st.warning(
        "База данных недоступна: проекты не сохраняются и не загружаются. "
        "Приложение работает без сохранения."
    )
    if error:
        st.error(f"Ошибка подключения к БД: {error}")
    if st.button("🔌 Повторить подключение"):
        st.session_state.pop(DB_ERROR_KEY, None)
        st.rerun()


def render_project_storage(repository: ProjectRepository, state: ProjectState) -> None:
    """Сохранение, загрузка и удаление проектов."""
    if st.button("💾 Сохранить в БД") and save_state(repository, state):
        st.success("Проект сохранён!")

    try:
        projects = repository.list_projects()
    except Exception as error:  # noqa: BLE001 - список проектов не критичен
        logger.warning("Не удалось получить список проектов", exc_info=True)
        if isinstance(error, UndefinedTable):
            st.error("Схема БД не применена: выполните `agentic-design-init-db`.")
        else:
            st.error(f"Не удалось получить список проектов: {error}")
        return

    st.write(f"Найдено проектов: {len(projects)}")
    labels = {p.id: f"{p.title} ({p.status})" for p in projects}
    selected = st.selectbox(
        "Загрузить проект",
        options=["", *labels],
        format_func=lambda pid: labels.get(pid, "Выберите проект..."),
    )
    if not selected:
        return

    load_col, delete_col = st.columns(2)
    with load_col:
        load_project(repository, selected)
    with delete_col, st.popover("🗑️ Удалить"):
        delete_project(repository, selected, state)


def load_project(repository: ProjectRepository, project_id: str) -> None:
    """Кнопка загрузки последнего снапшота проекта в сессию."""
    if not st.button("📂 Загрузить"):
        return
    try:
        loaded = repository.load_latest(project_id)
    except Exception as error:  # noqa: BLE001 - показываем причину
        st.error(f"Не удалось загрузить проект: {error}")
        return
    if loaded is None:
        st.error("Снапшот проекта не найден.")
        return
    st.session_state[STATE_KEY] = loaded
    st.rerun()


def delete_project(
    repository: ProjectRepository, project_id: str, state: ProjectState
) -> None:
    """Подтверждение и удаление проекта; текущий проект сбрасывается."""
    st.warning("Удалить проект безвозвратно?")
    if not st.button("Да, удалить"):
        return
    try:
        repository.delete(project_id)
    except Exception as error:  # noqa: BLE001 - показываем причину
        st.error(f"Не удалось удалить проект: {error}")
        return
    if project_id == state.project_id:
        st.session_state[STATE_KEY] = new_state()
    st.rerun()


def render_question_inputs(state: ProjectState) -> list[Answer]:
    """Отдельный ввод на каждый открытый вопрос; возвращает собранные ответы."""
    waiting = [q for q in state.open_questions if q.status == "waiting_user"]
    if not waiting:
        return []
    st.subheader("Вопросы агентов")
    answers: list[Answer] = []
    for question in waiting:
        with st.container(border=True):
            st.markdown(f"**{question.question}**  \n_Спрашивает: {question.asked_by}_")
            choice: str | None = None
            if question.options:
                choice = st.radio(
                    "Вариант ответа",
                    [*question.options, CUSTOM_OPTION],
                    index=None,
                    key=f"choice_{question.id}",
                    label_visibility="collapsed",
                )
            custom_text = st.text_input(
                "Свой ответ", key=f"custom_{question.id}", placeholder="Ваш ответ"
            )
            skipped = st.checkbox("Пропустить", key=f"skip_{question.id}")
            answers.append(collect_answer(question, choice, custom_text, skipped))
    return answers


def execute_round(
    graph: RoundGraph,
    repository: ProjectRepository | None,
    round_input: ProjectState,
    save_input: bool = True,
) -> ProjectState | None:
    """Сохраняет вход, запускает раунд и сохраняет результат.

    ``save_input=False`` - для повтора раунда: вход уже сохранён ранее, и
    дублировать снапшот не нужно.

    Возвращает итоговое состояние или ``None`` при сбое. Состояние сессии здесь
    не меняется: это делает вызывающий код после успеха.
    """
    if save_input:
        save_state(repository, round_input)
    with st.status("Агенты обсуждают проект...", expanded=True) as status:

        def on_status(node: str) -> None:
            st.write(f"✔ {describe_node(node)}")

        try:
            # Репозиторий (синхронный) здесь не используется: только граф
            result = asyncio.run(
                run_round(graph, round_input, on_status, connect_client())
            )
        except Exception as error:  # noqa: BLE001 - сбой графа показываем в UI
            logger.exception("Раунд завершился исключением")
            status.update(label="Раунд завершился ошибкой", state="error")
            st.error(f"Ошибка выполнения раунда: {type(error).__name__}: {error}")
            return None
        status.update(label="Раунд завершён", state="complete", expanded=False)
    save_state(repository, result)
    return result


def render_controls(
    state: ProjectState,
    graph: RoundGraph | None,
    repository: ProjectRepository | None,
    answers: list[Answer],
) -> None:
    """Общее поле ввода, кнопки запуска и повтора раунда."""
    label = (
        "Опишите вашу идею:"
        if state.clarification_round == 0
        else "Комментарий к проекту (необязательно, если отвечаете на вопросы):"
    )
    comment = st.text_area(
        label, height=150, key=f"comment_{state.project_id}_{state.clarification_round}"
    )

    completed = state.current_phase == "completed"
    if state.last_error and completed:
        # Раунд завершён, но документ собран запасным способом (сбой doc_gen)
        st.warning(
            "Итоговое ТЗ сформировано запасным способом (граф знаний без "
            f"обработки LLM): {state.last_error}"
        )
    elif state.last_error:
        st.error(f"Последний раунд завершился с ошибкой: {state.last_error}")

    if completed:
        st.success("Проект завершён: итоговое ТЗ сформировано.")

    blocked = graph is None or completed
    # После ошибки раунда предлагается только повтор: ввод уже в состоянии
    start = st.button(
        "Запустить итерацию обсуждения",
        disabled=blocked or bool(state.last_error),
    )
    # Для завершённого проекта повтор не нужен: документ уже есть
    retry = (
        bool(state.last_error)
        and not completed
        and st.button("Повторить раунд", disabled=blocked)
    )

    if graph is None or not (start or retry):
        return
    if retry:
        # Повтор с тем же состоянием, без нового ввода
        round_input = state
    elif can_start_round(state, comment, answers):
        round_input = prepare_round_input(state, comment, answers)
    else:
        st.warning(
            "Введите описание идеи."
            if state.clarification_round == 0
            else "Введите комментарий, ответьте на вопрос или пропустите его."
        )
        return

    result = execute_round(graph, repository, round_input, save_input=not retry)
    if result is not None:
        st.session_state[STATE_KEY] = result
        st.rerun()


def render_report(report: AgentReport) -> None:
    """Отчёт одного агента: ошибка или анализ с замечаниями."""
    title = f"{report.role} ({report.phase}), токенов: {report.tokens}"
    with st.expander(title):
        if report.error:
            st.warning(f"Ошибка агента: {report.error}")
        if report.output is None:
            return
        st.markdown(report.output.analysis)
        if report.output.concerns:
            st.markdown("**Замечания:**")
            for concern in report.output.concerns:
                st.markdown(f"- {concern}")


def render_results(state: ProjectState) -> None:
    """Граф знаний, отчёты последнего раунда, журнал решений и документы."""
    graph_tab, reports_tab, decisions_tab = st.tabs(
        ["Граф знаний", "Отчёты последнего раунда", "Журнал решений"]
    )
    with graph_tab:
        for name in KnowledgeGraph.model_fields:
            block = getattr(state.knowledge_graph, name)
            with st.expander(
                f"{BLOCK_LABELS.get(name, name)} ({block.status}, v{block.version})",
                expanded=bool(block.text or block.items),
            ):
                st.markdown(block.text or "_Пока пусто_")
                for item in block.items:
                    st.markdown(f"- {item}")
    with reports_tab:
        reports = [*state.analysis_reports, *state.critique_reports]
        if not reports:
            st.caption("Отчётов нет: раунд ещё не запускался или проект загружен.")
        for report in reports:
            render_report(report)
    with decisions_tab:
        if not state.decision_log:
            st.caption("Решений пока нет.")
        for entry in state.decision_log:
            st.markdown(
                f"**{entry.decision}**  \n{entry.reason}  \n"
                f"_{entry.timestamp}; за: {', '.join(entry.agreed_by) or '-'}; "
                f"против: {', '.join(entry.dissented_by) or '-'}_"
            )

    for name, content in state.generated_docs.items():
        st.divider()
        st.download_button(
            f"📥 Скачать {name}", data=content, file_name=name, mime="text/markdown"
        )
        with st.expander(f"Предпросмотр {name}"):
            st.markdown(content)


def main() -> None:
    """Точка входа страницы: собирает ресурсы и рисует интерфейс."""
    configure_logging()
    st.set_page_config(page_title="Agentic Design Group", layout="wide")

    repository = connect_repository()
    graph, graph_error = connect_graph()

    st.title("🚀 Agentic Design Group MVP")
    st.markdown(
        "Аналитический департамент: группа агентов (PM, Архитектор, UX и QA) "
        "совместно проектирует документацию вашего проекта."
    )
    if graph_error is not None:
        st.error(
            f"Запуск раундов недоступен: {graph_error}. "
            "Проверьте OPENROUTER_API_KEY в окружении или .env."
        )

    render_sidebar(repository)
    state = current_state()
    answers = render_question_inputs(state)
    render_controls(state, graph, repository, answers)
    render_results(state)


main()
