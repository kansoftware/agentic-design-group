"""CLI инициализации схемы БД (agentic-design-init-db)."""

import logging

import psycopg
from psycopg_pool import ConnectionPool, PoolTimeout

from agentic_design_group.core.config import get_config
from agentic_design_group.db.repository import ProjectRepository, create_pool
from agentic_design_group.logging_setup import configure_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Применяет схему к базе из POSTGRES_URL; при ошибке выходит с кодом 1."""
    configure_logging()
    pool: ConnectionPool | None = None
    try:
        pool = create_pool(get_config().POSTGRES_URL, min_size=0, max_size=1)
        ProjectRepository(pool).ensure_schema()
    except (psycopg.Error, PoolTimeout) as exc:
        logger.error("Не удалось инициализировать базу данных: %s", exc)
        raise SystemExit(1) from exc
    finally:
        if pool is not None:
            pool.close()


if __name__ == "__main__":
    main()
