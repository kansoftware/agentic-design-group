"""Smoke-тесты Streamlit-приложения через ``AppTest`` (без сети и БД).

``AppTest`` выполняет скрипт в том же процессе, а приложение обращается к
фабрикам через модуль ``resources``, поэтому тесты подменяют их на модуле.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from psycopg.errors import UndefinedTable
from streamlit.testing.v1 import AppTest

import agentic_design_group.ui.app as app_module
from agentic_design_group.core.state import OpenQuestion, ProjectState
from agentic_design_group.db.repository import ProjectSummary
from agentic_design_group.graph.builder import build_graph
from agentic_design_group.ui import resources
from tests.test_graph import make_client, make_config, synthesis

APP_PATH = str(Path(app_module.__file__).resolve())
START_BUTTON = "Запустить итерацию обсуждения"


class FakeRepository:
    """Репозиторий в памяти с интерфейсом ProjectRepository."""

    def __init__(self) -> None:
        self.saved: list[ProjectState] = []
        self.projects: list[ProjectSummary] = []

    def save(self, state: ProjectState) -> None:
        self.saved.append(state.model_copy(deep=True))

    def list_projects(self) -> list[ProjectSummary]:
        return self.projects

    def load_latest(self, project_id: str) -> ProjectState | None:
        return None

    def delete(self, project_id: str) -> None:
        return None


def raiser(error: Exception) -> Callable[[], Any]:
    """Фабрика, всегда бросающая заданное исключение."""

    def factory() -> Any:
        raise error

    return factory


@pytest.fixture
def repository(monkeypatch: pytest.MonkeyPatch) -> FakeRepository:
    """Подменяет фабрику репозитория на фейковый."""
    fake = FakeRepository()
    monkeypatch.setattr(resources, "get_repository", lambda: fake)
    return fake


@pytest.fixture
def graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Подменяет фабрику графа на граф с FakeLLMClient."""
    compiled = build_graph(make_client(synth=synthesis()), make_config())
    monkeypatch.setattr(resources, "get_graph", lambda: compiled)


def run_app() -> AppTest:
    """Запускает приложение; таймаут с запасом на параллельные узлы графа."""
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


def test_renders_without_exceptions(repository: FakeRepository, graph: None) -> None:
    at = run_app()

    assert not at.exception
    assert not at.error
    assert at.title[0].value.endswith("Agentic Design Group MVP")
    assert [b.label for b in at.button if b.label == START_BUTTON]
    # Блоки графа знаний: 6 раскрывающихся секций
    assert len([e for e in at.expander if "(draft" in e.label]) == 6


def test_repository_error_shows_warning_and_app_works(graph: None) -> None:
    resources_error = raiser(ConnectionError("нет соединения"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(resources, "get_repository", resources_error)
        at = run_app()

    assert not at.exception
    assert any("нет соединения" in e.value for e in at.error)
    assert at.warning
    assert any("Повторить подключение" in b.label for b in at.button)
    # Виджеты сохранения и загрузки скрыты
    assert not any("Сохранить в БД" in b.label for b in at.button)
    assert not at.selectbox
    # Запуск раунда при этом доступен
    assert not [b for b in at.button if b.label == START_BUTTON and b.disabled]


def test_graph_error_shows_error_and_blocks_round(
    repository: FakeRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        resources, "get_graph", raiser(ValueError("OPENROUTER_API_KEY must be set"))
    )

    at = run_app()

    assert not at.exception
    assert any("OPENROUTER_API_KEY" in e.value for e in at.error)
    start = [b for b in at.button if b.label == START_BUTTON]
    assert start
    assert start[0].disabled
    # Страница отрисована полностью
    assert at.text_area


def test_empty_first_round_shows_warning(
    repository: FakeRepository, graph: None
) -> None:
    at = run_app()
    at.button[_index(at, START_BUTTON)].click().run()

    assert not at.exception
    assert any("Введите описание идеи" in w.value for w in at.warning)
    assert repository.saved == []


def test_round_advances_with_fake_graph(
    repository: FakeRepository, graph: None
) -> None:
    at = run_app()
    at.text_area[0].set_value("Приложение для учёта задач")
    at.button[_index(at, START_BUTTON)].click().run()

    assert not at.exception
    state: ProjectState = at.session_state["project_state"]
    assert state.clarification_round == 1
    assert state.knowledge_graph.business_goals.text == "Цели проекта"
    assert [u.text for u in state.user_inputs] == ["Приложение для учёта задач"]
    # Вход раунда и результат сохранены
    assert [s.clarification_round for s in repository.saved] == [0, 1]
    # Вопрос синтеза отображается отдельным вводом
    assert any(t.key and t.key.startswith("custom_Q-") for t in at.text_input)
    assert any(c.label == "Пропустить" for c in at.checkbox)
    assert not at.error


def test_failed_round_keeps_session_state(
    repository: FakeRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    compiled = build_graph(
        make_client(synth=RuntimeError("сбой синтеза")), make_config()
    )
    monkeypatch.setattr(resources, "get_graph", lambda: compiled)

    at = run_app()
    at.text_area[0].set_value("Идея")
    at.button[_index(at, START_BUTTON)].click().run()

    assert not at.exception
    state: ProjectState = at.session_state["project_state"]
    # Раунд не засчитан, состояние с ошибкой показано и доступен повтор
    assert state.clarification_round == 0
    assert state.last_error is not None
    assert any("сбой синтеза" in e.value for e in at.error)
    assert any(b.label == "Повторить раунд" for b in at.button)


def test_retry_after_failure_does_not_duplicate_user_input(
    repository: FakeRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[int] = []

    def flaky_synthesis(messages: Any) -> Any:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("сбой синтеза")
        return synthesis()

    compiled = build_graph(make_client(synth=flaky_synthesis), make_config())
    monkeypatch.setattr(resources, "get_graph", lambda: compiled)

    at = run_app()
    at.text_area[0].set_value("Идея")
    at.button[_index(at, START_BUTTON)].click().run()

    # После ошибки: запуск отключён, предлагается только повтор
    assert not at.exception
    assert at.session_state["project_state"].last_error
    assert at.button[_index(at, START_BUTTON)].disabled
    assert not at.button[_index(at, "Повторить раунд")].disabled
    # Первая попытка: сохранены вход и результат (с last_error)
    assert [s.last_error is None for s in repository.saved] == [True, False]

    at.button[_index(at, "Повторить раунд")].click().run()

    assert not at.exception
    state: ProjectState = at.session_state["project_state"]
    assert state.clarification_round == 1
    assert state.last_error is None
    assert [u.text for u in state.user_inputs] == ["Идея"]
    assert not any(b.label == "Повторить раунд" for b in at.button)
    assert len(attempts) == 2
    # Повтор не сохраняет вход заново: добавлен только результат
    assert len(repository.saved) == 3
    assert repository.saved[-1].clarification_round == 1


def test_answering_question_marks_it_answered(
    repository: FakeRepository, graph: None
) -> None:
    seeded = ProjectState(
        project_id="p1",
        title="Проект",
        clarification_round=1,
        open_questions=[
            OpenQuestion(
                id="Q-1",
                question="Платформа?",
                options=["web", "mobile"],
                asked_by="PM",
            ),
            OpenQuestion(id="Q-2", question="Бюджет?", asked_by="PM"),
        ],
    )
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["project_state"] = seeded
    at.run()
    assert not at.exception

    at.radio(key="choice_Q-1").set_value("mobile")
    at.text_input(key="custom_Q-2").set_value("100 тысяч")
    at.button[_index(at, START_BUTTON)].click().run()

    assert not at.exception
    round_input = repository.saved[0]
    answers = {q.id: (q.status, q.user_answer) for q in round_input.open_questions}
    assert answers == {"Q-1": ("answered", "mobile"), "Q-2": ("answered", "100 тысяч")}
    assert at.session_state["project_state"].clarification_round == 2


def test_skipping_question_marks_it_skipped(
    repository: FakeRepository, graph: None
) -> None:
    seeded = ProjectState(
        project_id="p1",
        title="Проект",
        clarification_round=1,
        open_questions=[OpenQuestion(id="Q-1", question="Бюджет?", asked_by="PM")],
    )
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["project_state"] = seeded
    at.run()

    at.checkbox(key="skip_Q-1").check()
    at.button[_index(at, START_BUTTON)].click().run()

    assert not at.exception
    assert repository.saved[0].open_questions[0].status == "skipped"


def test_download_button_for_generated_docs(
    repository: FakeRepository, graph: None
) -> None:
    seeded = ProjectState(
        project_id="p1",
        title="Проект",
        clarification_round=3,
        current_phase="completed",
        generated_docs={"PRD.md": "# ТЗ"},
    )
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["project_state"] = seeded
    at.run()

    assert not at.exception
    assert [b.label for b in at.download_button] == ["📥 Скачать PRD.md"]
    assert any("PRD.md" in e.label for e in at.expander)
    # Запуск раунда для завершённого проекта отключён
    assert at.button[_index(at, START_BUTTON)].disabled


def test_completed_with_fallback_doc_shows_warning_not_error(
    repository: FakeRepository, graph: None
) -> None:
    seeded = ProjectState(
        project_id="p1",
        title="Проект",
        clarification_round=3,
        current_phase="completed",
        last_error="Ошибка генерации документа: сбой",
        generated_docs={"PRD.md": "# запасной"},
    )
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["project_state"] = seeded
    at.run()

    assert not at.exception
    assert not at.error
    assert any("запасным способом" in w.value for w in at.warning)
    assert [b.label for b in at.download_button] == ["📥 Скачать PRD.md"]
    assert not any(b.label == "Повторить раунд" for b in at.button)


def test_missing_schema_shows_init_db_hint(
    repository: FakeRepository, graph: None
) -> None:
    def no_tables() -> list[ProjectSummary]:
        raise UndefinedTable('relation "projects" does not exist')

    repository.list_projects = no_tables  # type: ignore[method-assign]
    at = run_app()

    assert not at.exception
    assert any("agentic-design-init-db" in e.value for e in at.error)


def test_other_list_error_shows_generic_message(
    repository: FakeRepository, graph: None
) -> None:
    def broken() -> list[ProjectSummary]:
        raise ConnectionError("обрыв")

    repository.list_projects = broken  # type: ignore[method-assign]
    at = run_app()

    assert not at.exception
    assert any("Не удалось получить список проектов" in e.value for e in at.error)
    assert not any("agentic-design-init-db" in e.value for e in at.error)


def test_saved_projects_are_listed(repository: FakeRepository, graph: None) -> None:
    repository.projects = [
        ProjectSummary("id-1", "Мой проект", "clarification", datetime.now(UTC))
    ]
    at = run_app()

    assert not at.exception
    assert at.selectbox[0].options[1] == "Мой проект (clarification)"


def _index(at: AppTest, label: str) -> int:
    """Индекс кнопки по подписи."""
    return next(i for i, b in enumerate(at.button) if b.label == label)
