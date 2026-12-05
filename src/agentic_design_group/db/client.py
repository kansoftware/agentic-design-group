import asyncio
import pathlib

import psycopg
from psycopg_pool import AsyncConnectionPool

from agentic_design_group.core.config import get_config
from agentic_design_group.core.state import ProjectState

# Путь к файлу схемы БД
SCHEMA_PATH = pathlib.Path(__file__).parent / "schema.sql"

# Пул соединений (инициализируется при необходимости)
_pool: AsyncConnectionPool | None = None
_current_loop: asyncio.AbstractEventLoop | None = None

async def get_pool():
    """Получение или создание пула соединений."""
    global _pool, _current_loop
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # Если цикла нет (вне асинхронного контекста), пул не создаем
        return None
    
    # Пересоздаем пул, если он не инициализирован или привязан к другому циклу событий
    if _pool is None or _current_loop != loop:
        if _pool is not None:
            # Не пытаемся закрывать пул из другого цикла событий, это приведет к ошибке.
            # Старый пул останется "висеть" в памяти до завершения процесса, 
            # но это меньшее зло, чем краш приложения.
            pass
        
        try:
            _pool = AsyncConnectionPool(
                conninfo=get_config().POSTGRES_URL, 
                min_size=0, 
                max_size=10,
                open=False,
                timeout=10.0
            )
            await _pool.open()
            _current_loop = loop
            print(f"Пул соединений инициализирован для loop {id(loop)}")
        except Exception as e:
            print(f"Ошибка при открытии пула соединений: {e}")
            _pool = None
            raise e
        
    return _pool

async def setup_database():
    """
    Инициализация таблиц базы данных путем выполнения schema.sql.
    """
    async with await psycopg.AsyncConnection.connect(get_config().POSTGRES_URL) as conn:
        if not SCHEMA_PATH.exists():
            raise FileNotFoundError(f"Файл схемы не найден: {SCHEMA_PATH}")
        
        with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
            sql = f.read()
        await conn.execute(sql)
        await conn.commit()
        print(f"База данных успешно инициализирована из {SCHEMA_PATH.name}.")

async def get_connection():
    """
    Получение асинхронного соединения из пула.
    """
    pool = await get_pool()
    if pool is None:
        # Fallback на прямое подключение, если пула нет
        return await psycopg.AsyncConnection.connect(get_config().POSTGRES_URL)
    return pool.connection()

async def save_project_state(state: ProjectState):
    """Сохранение состояния проекта в БД."""
    async with await get_connection() as conn:
        # Обновляем проект
        await conn.execute(
            """
            INSERT INTO projects (id, title, status)
            VALUES (%s, %s, %s)
            ON CONFLICT (id) DO UPDATE 
            SET title = EXCLUDED.title, status = EXCLUDED.status, updated_at = NOW()
            """,
            (state.project_id, state.title, state.current_phase)
        )
        
        # Сохраняем снапшот
        state_json = state.model_dump_json(exclude={"messages", "agent_outputs"})
        await conn.execute(
            """
            INSERT INTO project_snapshots (project_id, round, state_json)
            VALUES (%s, %s, %s)
            """,
            (state.project_id, state.clarification_round, state_json)
        )
        await conn.commit()

async def get_all_projects() -> list[dict]:
    """Получение списка всех проектов."""
    async with await get_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT id, title, status, updated_at FROM projects ORDER BY updated_at DESC")
            rows = await cur.fetchall()
            return [{"id": str(r[0]), "title": r[1], "status": r[2], "updated_at": r[3]} for r in rows]

async def load_project_state(project_id: str) -> ProjectState | None:
    """Загрузка последнего состояния проекта."""
    async with await get_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT state_json FROM project_snapshots 
                WHERE project_id = %s 
                ORDER BY round DESC, created_at DESC LIMIT 1
                """,
                (project_id,)
            )
            row = await cur.fetchone()
            if row:
                return ProjectState.model_validate(row[0])
            return None

async def delete_project(project_id: str):
    """Удаление проекта из БД с очисткой связанных таблиц."""
    async with await get_connection() as conn:
        # Удаляем связанные записи явно (в дополнение к ON DELETE CASCADE)
        await conn.execute("DELETE FROM messages WHERE project_id = %s", (project_id,))
        await conn.execute("DELETE FROM project_snapshots WHERE project_id = %s", (project_id,))
        await conn.execute("DELETE FROM projects WHERE id = %s", (project_id,))
        await conn.commit()
