import pathlib
import psycopg
from psycopg_pool import AsyncConnectionPool
from core.config import Config

# Путь к файлу схемы БД
SCHEMA_PATH = pathlib.Path(__file__).parent / "schema.sql"

# Пул соединений (инициализируется при необходимости)
_pool: AsyncConnectionPool | None = None

async def get_pool():
    """Получение или создание пула соединений."""
    global _pool
    if _pool is None:
        _pool = AsyncConnectionPool(conninfo=Config.POSTGRES_URL, open=False)
        await _pool.open()
    return _pool

async def setup_database():
    """
    Инициализация таблиц базы данных путем выполнения schema.sql.
    """
    async with await psycopg.AsyncConnection.connect(Config.POSTGRES_URL) as conn:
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
    return pool.connection()
