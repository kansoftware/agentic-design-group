from langgraph.graph import StateGraph, END
from core.state import ProjectState
from .nodes import (
    input_node, fan_out_node, fan_out_router,
    pm_node, arch_node, ux_node, qa_node,
    synthesize_node, consensus_check, iteration_check,
    wait_user_node, timeout_node, doc_gen_node
)

def build_graph(checkpointer=None):
    """
    Сборка и компиляция графа состояний.
    
    Args:
        checkpointer: Опциональный объект для сохранения чекпоинтов (например, PostgresSaver).
        
    Returns:
        CompiledGraph: Скомпилированный граф LangGraph.
    """
    # Инициализация графа на основе схемы ProjectState
    workflow = StateGraph(ProjectState)

    # Регистрация всех узлов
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

    # Определение ребер и логики переходов
    workflow.set_entry_point("input_node")
    
    # От ввода к диспетчеру параллельного запуска
    workflow.add_edge("input_node", "fan_out_node")

    # Параллельный запуск 4-х агентов (Fan-Out)
    workflow.add_conditional_edges(
        "fan_out_node",
        fan_out_router,
        ["pm_node", "arch_node", "ux_node", "qa_node"]
    )

    # Сбор результатов всех агентов в узел синтеза (Fan-In)
    for agent in ["pm_node", "arch_node", "ux_node", "qa_node"]:
        workflow.add_edge(agent, "synthesize_node")

    # Проверка консенсуса после синтеза
    workflow.add_conditional_edges(
        "synthesize_node",
        consensus_check,
        {
            "ready": "doc_gen_node", # Если все готово - генерируем документы
            "needs_clarification": "iteration_check" # Иначе проверяем итерации
        }
    )
    
    # Узел проверки лимита раундов уточнения
    workflow.add_node("iteration_check", iteration_check)
    workflow.add_conditional_edges(
        "iteration_check",
        lambda x: x, # iteration_check возвращает строку напрямую
        {
            "timeout": "timeout_node", # Превышен лимит - идем в таймаут
            "continue": "wait_user_node" # Иначе ждем ответа пользователя
        }
    )

    # Точки выхода из графа
    workflow.add_edge("wait_user_node", END) # Остановка для ожидания ввода
    workflow.add_edge("timeout_node", "doc_gen_node") # Таймаут ведет к генерации того, что есть
    workflow.add_edge("doc_gen_node", END) # Завершение работы

    # Компиляция графа с поддержкой прерываний перед ожиданием пользователя
    if checkpointer:
        return workflow.compile(
            checkpointer=checkpointer, 
            interrupt_before=["wait_user_node"]
        )
    
    return workflow.compile(interrupt_before=["wait_user_node"])
