"""Тесты фабрик ресурсов UI (без реальной БД и сети)."""

from typing import Any

import pytest

from agentic_design_group.agents.llm import OpenRouterClient
from agentic_design_group.db.repository import ProjectRepository
from agentic_design_group.ui import resources
from agentic_design_group.ui.logic import budget_fraction
from tests.test_graph import make_config


class FakePool:
    """Пул-заглушка: запоминает закрытие."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_create_repository_checks_connection_without_applying_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = FakePool()
    calls: list[str] = []
    monkeypatch.setattr(resources, "create_pool", lambda url: pool)
    monkeypatch.setattr(
        ProjectRepository, "check_connection", lambda self: calls.append("check")
    )

    def forbidden(self: Any) -> None:
        raise AssertionError("приложение не должно применять схему")

    monkeypatch.setattr(ProjectRepository, "ensure_schema", forbidden)

    repository = resources.create_repository(make_config())

    assert isinstance(repository, ProjectRepository)
    assert calls == ["check"]
    assert not pool.closed


def test_create_repository_closes_pool_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = FakePool()

    def fail(self: Any) -> None:
        raise ConnectionError("БД недоступна")

    monkeypatch.setattr(resources, "create_pool", lambda url: pool)
    monkeypatch.setattr(ProjectRepository, "check_connection", fail)

    with pytest.raises(ConnectionError):
        resources.create_repository(make_config())
    assert pool.closed


def test_create_client_requires_api_key() -> None:
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        resources.create_client(make_config())


def test_create_client_with_key() -> None:
    client = resources.create_client(make_config(OPENROUTER_API_KEY="sk-test"))
    assert isinstance(client, OpenRouterClient)


@pytest.mark.parametrize(
    ("used", "budget", "expected"),
    [(0, 100, 0.0), (50, 100, 0.5), (150, 100, 1.0), (1, 0, 1.0), (-5, 100, 0.0)],
)
def test_budget_fraction(used: int, budget: int, expected: float) -> None:
    assert budget_fraction(used, budget) == expected
