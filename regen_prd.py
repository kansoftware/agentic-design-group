# regen_prd.py — разовая перегенерация итогового ТЗ проекта
import asyncio
import sys

from agentic_design_group.agents.llm import OpenRouterClient
from agentic_design_group.core.config import get_config
from agentic_design_group.db.repository import ProjectRepository, create_pool
from agentic_design_group.graph.nodes import make_nodes

async def regenerate(project_id: str) -> None:
    config = get_config()
    pool = create_pool(config.POSTGRES_URL)
    client = OpenRouterClient(config)
    try:
        repo = ProjectRepository(pool)
        state = repo.load_latest(project_id)
        if state is None:
            sys.exit(f"Проект {project_id} не найден")
        update = await make_nodes(client, config).doc_gen(state)
        if "last_error" in update:
            sys.exit(f"Генерация снова не удалась: {update['last_error']}")
        # Узел не сбрасывает прежнюю ошибку, поэтому сбрасываем её сами
        new_state = state.model_copy(
            update={
                "generated_docs": update["generated_docs"],
                "current_phase": update["current_phase"],
                "total_tokens_used": state.total_tokens_used
                + update.get("total_tokens_used", 0),
                "last_error": None,
            }
        )
        repo.save(new_state)
    finally:
        await client.aclose()
        pool.close()

if __name__ == "__main__":
    asyncio.run(regenerate(sys.argv[1]))