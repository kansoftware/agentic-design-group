"""Тесты ProjectRepository: с фейковым пулом и (опционально) с реальной БД."""

import json
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest
from psycopg_pool import ConnectionPool, PoolTimeout

from agentic_design_group.core.state import (
    AgentReport,
    ProjectState,
    UserInput,
)
from agentic_design_group.db import cli
from agentic_design_group.db.repository import (
    ProjectRepository,
    ProjectSummary,
    create_pool,
)

TEST_URL = os.environ.get("TEST_POSTGRES_URL")


# ---------- Фейки пула ----------


class FakeCursor:
    """Результат execute с заранее заданными строками."""

    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class FakeConnection:
    """Соединение, записывающее вызовы execute и границы транзакции."""

    def __init__(self, rows: list[tuple[Any, ...]], events: list[Any]) -> None:
        self._rows = rows
        self.events = events

    def execute(self, query: str, params: Any = None) -> FakeCursor:
        self.events.append(("execute", query, params))
        return FakeCursor(self._rows)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        self.events.append(("begin",))
        yield
        self.events.append(("commit",))


class FakePool:
    """Пул, выдающий одно и то же фейковое соединение."""

    def __init__(self, rows: list[tuple[Any, ...]] | None = None) -> None:
        self.events: list[Any] = []
        self.checkouts = 0
        self._conn = FakeConnection(rows or [], self.events)

    @contextmanager
    def connection(self) -> Iterator[FakeConnection]:
        self.checkouts += 1
        yield self._conn


def make_repo(
    rows: list[tuple[Any, ...]] | None = None,
) -> tuple[ProjectRepository, FakePool]:
    pool = FakePool(rows)
    return ProjectRepository(pool), pool  # type: ignore[arg-type]


def make_state(**kwargs: Any) -> ProjectState:
    return ProjectState(
        project_id=kwargs.pop("project_id", str(uuid.uuid4())),
        title=kwargs.pop("title", "Проект"),
        **kwargs,
    )


# ---------- Тесты без БД ----------


class TestSaveWithFakePool:
    def test_save_single_transaction_and_params(self) -> None:
        repo, pool = make_repo()
        state = make_state(
            title="Мой проект",
            current_phase="completed",
            clarification_round=3,
            user_inputs=[UserInput(round=3, text="идея")],
            analysis_reports=[AgentReport(role="PM", phase="analysis")],
            critique_reports=[AgentReport(role="QA", phase="critique")],
        )

        repo.save(state)

        assert pool.checkouts == 1
        kinds = [e[0] for e in pool.events]
        assert kinds == ["begin", "execute", "execute", "commit"]

        _, upsert_sql, upsert_params = pool.events[1]
        assert "INSERT INTO projects" in upsert_sql
        assert "ON CONFLICT (id) DO UPDATE" in upsert_sql
        assert upsert_params == (state.project_id, "Мой проект", "completed")

        _, snap_sql, snap_params = pool.events[2]
        assert "INSERT INTO project_snapshots" in snap_sql
        assert snap_params[0] == state.project_id
        assert snap_params[1] == 3
        data = json.loads(snap_params[2])
        assert data["user_inputs"][0]["text"] == "идея"
        assert "analysis_reports" not in data
        assert "critique_reports" not in data
        assert data["title"] == "Мой проект"

    def test_save_roundtrip_json_loadable(self) -> None:
        repo, pool = make_repo()
        state = make_state(
            user_inputs=[UserInput(round=1, text="x")],
            generated_docs={"a.md": "# A"},
        )
        repo.save(state)
        snapshot = pool.events[2][2][2]

        loader, _ = make_repo([(snapshot,)])
        loaded = loader.load_latest(state.project_id)

        assert loaded is not None
        assert loaded.user_inputs == state.user_inputs
        assert loaded.generated_docs == {"a.md": "# A"}


class TestLoadLatestWithFakePool:
    def test_none_when_no_rows(self) -> None:
        repo, _ = make_repo([])
        assert repo.load_latest("p1") is None

    def test_parses_dict(self) -> None:
        state = make_state(title="Из dict", clarification_round=2)
        payload = json.loads(state.model_dump_json())
        repo, pool = make_repo([(payload,)])

        loaded = repo.load_latest(state.project_id)

        assert loaded is not None
        assert loaded.title == "Из dict"
        assert loaded.clarification_round == 2
        _, sql, params = pool.events[0]
        assert "ORDER BY round DESC" in sql
        assert params == (state.project_id,)

    def test_parses_str(self) -> None:
        state = make_state(title="Из str")
        repo, _ = make_repo([(state.model_dump_json(),)])
        loaded = repo.load_latest(state.project_id)
        assert loaded is not None
        assert loaded.title == "Из str"


class TestListAndDeleteWithFakePool:
    def test_list_projects_maps_rows(self) -> None:
        pid = uuid.uuid4()
        ts = datetime(2026, 1, 1, tzinfo=UTC)
        repo, pool = make_repo([(pid, "Т", "clarification", ts)])

        result = repo.list_projects()

        assert result == [ProjectSummary(str(pid), "Т", "clarification", ts)]
        assert "ORDER BY updated_at DESC" in pool.events[0][1]

    def test_delete_only_projects_row(self) -> None:
        repo, pool = make_repo()
        repo.delete("p1")
        assert len(pool.events) == 1
        _, sql, params = pool.events[0]
        assert sql.strip() == "DELETE FROM projects WHERE id = %s"
        assert params == ("p1",)

    def test_check_connection_executes_select_1(self) -> None:
        repo, pool = make_repo()
        repo.check_connection()
        assert pool.checkouts == 1
        assert [e[1] for e in pool.events] == ["SELECT 1"]

    def test_check_connection_propagates_errors(self) -> None:
        class BrokenPool:
            @contextmanager
            def connection(self) -> Iterator[None]:
                raise ConnectionError("нет соединения")
                yield

        repo = ProjectRepository(BrokenPool())  # type: ignore[arg-type]
        with pytest.raises(ConnectionError):
            repo.check_connection()

    def test_ensure_schema_executes_schema_sql(self) -> None:
        repo, pool = make_repo()
        repo.ensure_schema()
        assert "CREATE TABLE IF NOT EXISTS projects" in pool.events[0][1]


# ---------- CLI ----------


class ClosablePool(FakePool):
    """Фейковый пул с close(); connection() может бросать заданную ошибку."""

    def __init__(self, error: Exception | None = None) -> None:
        super().__init__()
        self.closed = 0
        self._error = error

    @contextmanager
    def connection(self) -> Iterator[FakeConnection]:
        if self._error is not None:
            raise self._error
        with super().connection() as conn:
            yield conn

    def close(self) -> None:
        self.closed += 1


class TestCli:
    def test_main_exits_on_operational_error(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def boom(*args: Any, **kwargs: Any) -> None:
            raise psycopg.OperationalError("нет соединения")

        monkeypatch.setattr(cli, "create_pool", boom)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1
        assert "нет соединения" in caplog.text

    def test_main_exits_on_pool_timeout_and_closes_pool(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pool = ClosablePool(PoolTimeout("таймаут"))
        monkeypatch.setattr(cli, "create_pool", lambda *a, **k: pool)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1
        assert pool.closed == 1

    def test_main_exits_on_generic_psycopg_error(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        error = psycopg.errors.InsufficientPrivilege("нет прав")
        pool = ClosablePool(error)
        monkeypatch.setattr(cli, "create_pool", lambda *a, **k: pool)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1
        assert "нет прав" in caplog.text
        assert pool.closed == 1

    def test_main_success_closes_pool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pool = ClosablePool()
        monkeypatch.setattr(cli, "create_pool", lambda *a, **k: pool)
        cli.main()
        assert "CREATE TABLE IF NOT EXISTS projects" in pool.events[0][1]
        assert pool.closed == 1


# ---------- Тесты с реальной БД ----------


@pytest.fixture
def db_pool() -> Iterator[ConnectionPool]:
    if not TEST_URL:
        pytest.skip("TEST_POSTGRES_URL не задан")
    pool = create_pool(TEST_URL, min_size=1, max_size=2)
    ProjectRepository(pool).ensure_schema()
    yield pool
    pool.close()


@pytest.fixture
def created_ids() -> list[str]:
    """Идентификаторы проектов, созданных тестом (удаляются после теста)."""
    return []


@pytest.fixture
def repo(
    db_pool: ConnectionPool, created_ids: list[str]
) -> Iterator[ProjectRepository]:
    repository = ProjectRepository(db_pool)
    yield repository
    for pid in created_ids:
        repository.delete(pid)


def _new_state(created_ids: list[str], **kwargs: Any) -> ProjectState:
    state = make_state(**kwargs)
    created_ids.append(state.project_id)
    return state


@pytest.mark.db
class TestRepositoryDb:
    def test_save_and_load_latest(
        self, repo: ProjectRepository, created_ids: list[str]
    ) -> None:
        state = _new_state(
            created_ids,
            clarification_round=1,
            user_inputs=[UserInput(round=1, text="идея")],
        )
        repo.save(state)
        state.clarification_round = 2
        state.title = "Новое имя"
        repo.save(state)

        loaded = repo.load_latest(state.project_id)

        assert loaded is not None
        assert loaded.clarification_round == 2
        assert loaded.title == "Новое имя"
        assert loaded.user_inputs[0].text == "идея"

    def test_check_connection_on_real_db(self, repo: ProjectRepository) -> None:
        repo.check_connection()

    def test_ensure_schema_is_idempotent(self, repo: ProjectRepository) -> None:
        repo.ensure_schema()
        repo.ensure_schema()

    def test_load_missing_returns_none(self, repo: ProjectRepository) -> None:
        assert repo.load_latest(str(uuid.uuid4())) is None

    def test_list_projects_ordered(
        self, repo: ProjectRepository, created_ids: list[str]
    ) -> None:
        first = _new_state(created_ids, title="Первый")
        second = _new_state(created_ids, title="Второй")
        repo.save(first)
        repo.save(second)
        repo.save(first)

        ids = [p.id for p in repo.list_projects()]

        assert ids.index(first.project_id) < ids.index(second.project_id)

    def test_delete_cascades_snapshots(
        self, repo: ProjectRepository, created_ids: list[str]
    ) -> None:
        state = _new_state(created_ids)
        repo.save(state)
        repo.delete(state.project_id)

        assert repo.load_latest(state.project_id) is None
        assert state.project_id not in [p.id for p in repo.list_projects()]
