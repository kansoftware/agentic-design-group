import asyncio
import logging
from psycopg_pool import AsyncConnectionPool
from core.config import Config

logging.basicConfig(level=logging.DEBUG)

async def test():
    print(f"Connecting to: {Config.POSTGRES_URL}")
    try:
        pool = AsyncConnectionPool(Config.POSTGRES_URL, open=False)
        await pool.open()
        print("Pool opened")
        async with pool.connection() as conn:
            print("Got connection")
            res = await conn.execute("SELECT 1")
            row = await res.fetchone()
            print(f"Query success: {row}")
        await pool.close()
        print("Pool closed")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test())
