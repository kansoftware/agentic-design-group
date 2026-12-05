"""Репозиторий проектов поверх синхронного пула соединений PostgreSQL."""

import logging
from dataclasses import dataclass
from datetime import datetime
from importlib.resources import files
from typing import Any

from psycopg_pool import ConnectionPool

from agentic_design_group.core.state import ProjectState

logger = logging.getLogger(__name__)

# Поля, которые не попадают в снапшот (накопление внутри одного раунда)
SNAPSHOT_EXCLUDE = {"analysis_reports", "critique_reports"}


@dataclass(frozen=True)
class ProjectSummary:
    """Краткая информация о проекте для списка."""

    id: str
    title: str
    status: str
    updated_at: datetime


def create_pool(
    url: str,
    *,
    min_size: int = 0,
    max_size: int = 5,
    timeout: float = 10.0,
) -> ConnectionPool:
    """Создаёт и открывает синхронный пул соединений."""
    return ConnectionPool(
        conninfo=url,
        min_size=min_size,
        max_size=max_size,
        timeout=timeout,
        open=True,
    )


class ProjectRepository:
    """Сохранение и загрузка состояния проектов."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def check_connection(self) -> None:
        """Проверяет доступность БД (``SELECT 1``); при сбое бросает исключение."""
        with self._pool.connection() as conn:
            conn.execute("SELECT 1")

    def ensure_schema(self) -> None:
        """Применяет schema.sql (схема идемпотентна)."""
        sql = (files("agentic_design_group.db") / "schema.sql").read_text(
            encoding="utf-8"
        )
        with self._pool.connection() as conn:
            conn.execute(sql)
        logger.info("Схема базы данных применена")

    def save(self, state: ProjectState) -> None:
        """Сохраняет проект и снапшот раунда в одной транзакции."""
        snapshot = state.model_dump_json(exclude=SNAPSHOT_EXCLUDE)
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                """
                INSERT INTO projects (id, title, status)
                VALUES (%s, %s, %s)
                ON CONFLICT (id) DO UPDATE
                SET title = EXCLUDED.title,
                    status = EXCLUDED.status,
                    updated_at = NOW()
                """,
                (state.project_id, state.title, state.current_phase),
            )
            conn.execute(
                """
                INSERT INTO project_snapshots (project_id, round, state_json)
                VALUES (%s, %s, %s::jsonb)
                """,
                (state.project_id, state.clarification_round, snapshot),
            )
        logger.info(
            "Проект %s сохранён (раунд %s)",
            state.project_id,
            state.clarification_round,
        )

    def load_latest(self, project_id: str) -> ProjectState | None:
        """Загружает последний снапшот проекта или None, если его нет."""
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT state_json
                FROM project_snapshots
                WHERE project_id = %s
                ORDER BY round DESC, created_at DESC
                LIMIT 1
                """,
                (project_id,),
            ).fetchone()
        if row is None:
            return None
        data: Any = row[0]
        if isinstance(data, (str, bytes, bytearray)):
            return ProjectState.model_validate_json(data)
        return ProjectState.model_validate(data)

    def list_projects(self) -> list[ProjectSummary]:
        """Возвращает проекты, свежие первыми."""
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, title, status, updated_at
                FROM projects
                ORDER BY updated_at DESC
                """
            ).fetchall()
        return [
            ProjectSummary(
                id=str(row[0]),
                title=row[1],
                status=row[2],
                updated_at=row[3],
            )
            for row in rows
        ]

    def delete(self, project_id: str) -> None:
        """Удаляет проект; снапшоты и сообщения удаляются каскадом."""
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM projects WHERE id = %s", (project_id,))
        logger.info("Проект %s удалён", project_id)
