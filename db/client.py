import psycopg
from core.config import Config

async def setup_database():
    """
    Инициализация таблиц базы данных путем выполнения schema.sql.
    """
    async with await psycopg.AsyncConnection.connect(Config.POSTGRES_URL) as conn:
        with open("db/schema.sql", "r", encoding="utf-8") as f:
            sql = f.read()
        await conn.execute(sql)
        await conn.commit()
        print("База данных успешно инициализирована.")

async def get_connection():
    """
    Получение асинхронного соединения с базой данных.
    """
    return await psycopg.AsyncConnection.connect(Config.POSTGRES_URL)
