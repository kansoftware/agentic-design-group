from langgraph.graph import END, StateGraph

from agentic_design_group.core.state import ProjectState
from agentic_design_group.graph.nodes import (
    arch_node,
    consensus_check,
    doc_gen_node,
    fan_out_node,
    fan_out_router,
    input_node,
    iteration_check,
    pm_node,
    qa_node,
    synthesize_node,
    timeout_node,
    ux_node,
    wait_user_node,
)


def build_graph(checkpointer=None):
    """
    Сборка и компиляция графа состояний.
    """
    workflow = StateGraph(ProjectState)

    # Регистрация узлов
    workflow.add_node("input_node", input_node)
    workflow.add_node("fan_out_node", fan_out_node)
    workflow.add_node("pm_node", pm_node)
    workflow.add_node("arch_node", arch_node)
    workflow.add_node("ux_node", ux_node)
    workflow.add_node("qa_node", qa_node)
    workflow.add_node("synthesize_node", synthesize_node)
    workflow.add_node("wait_user_node", wait_user_node)
    workflow.add_node("timeout_node", timeout_node)
    workflow.add_node("doc_gen_node", doc_gen_node)

    # Логика переходов
    workflow.set_entry_point("input_node")
    workflow.add_edge("input_node", "fan_out_node")

    # Fan-Out: параллельный запуск
    # В LangGraph 0.2+ Send используется для map-reduce. 
    # Если мы хотим просто параллельный запуск фиксированных узлов, 
    # можно использовать обычные ребра к нескольким узлам.
    # fan_out_router возвращает список Send, что правильно для динамического запуска.
    workflow.add_conditional_edges(
        "fan_out_node",
        fan_out_router,
        # Список узлов-адресатов для валидации
        ["pm_node", "arch_node", "ux_node", "qa_node"]
    )

    # Fan-In: сбор результатов
    workflow.add_edge("pm_node", "synthesize_node")
    workflow.add_edge("arch_node", "synthesize_node")
    workflow.add_edge("ux_node", "synthesize_node")
    workflow.add_edge("qa_node", "synthesize_node")

    # Проверка консенсуса и лимита итераций
    def main_router(state: ProjectState) -> str:
        # 1. Проверяем консенсус (есть ли вопросы к пользователю)
        if consensus_check(state) == "ready":
            return "ready"
        
        # 2. Если не готовы, проверяем лимит итераций
        return iteration_check(state)

    workflow.add_conditional_edges(
        "synthesize_node",
        main_router,
        {
            "ready": "doc_gen_node",
            "timeout": "timeout_node",
            "continue": "wait_user_node"
        }
    )

    # Цикл диалога: после ожидания пользователя возвращаемся в начало раунда
    workflow.add_edge("wait_user_node", "fan_out_node")
    
    # Точки выхода
    workflow.add_edge("timeout_node", "doc_gen_node")
    workflow.add_edge("doc_gen_node", END)

    # Компиляция с прерыванием
    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["wait_user_node"]
    )
