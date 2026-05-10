import asyncio
from db.client import get_all_projects
from core.config import Config

async def test():
    print(f"URL: {Config.POSTGRES_URL}")
    projects = await get_all_projects()
    print(f"Projects found: {len(projects)}")
    for p in projects:
        print(p)

if __name__ == "__main__":
    asyncio.run(test())
