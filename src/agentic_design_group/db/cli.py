"""CLI инициализации схемы БД (agentic-design-init-db)."""

import logging

import psycopg
from psycopg_pool import PoolTimeout

from agentic_design_group.core.config import get_config
from agentic_design_group.db.repository import ProjectRepository, create_pool
from agentic_design_group.logging_setup import configure_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Применяет схему к базе из POSTGRES_URL; при ошибке выходит с кодом 1."""
    configure_logging()
    try:
        pool = create_pool(get_config().POSTGRES_URL, min_size=1, max_size=1)
    except (psycopg.OperationalError, PoolTimeout) as exc:
        logger.error("Не удалось подключиться к базе данных: %s", exc)
        raise SystemExit(1) from exc
    try:
        ProjectRepository(pool).ensure_schema()
    except (psycopg.OperationalError, PoolTimeout) as exc:
        logger.error("Не удалось применить схему базы данных: %s", exc)
        raise SystemExit(1) from exc
    finally:
        pool.close()


if __name__ == "__main__":
    main()
