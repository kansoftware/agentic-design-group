"""Сборка графа одного раунда обсуждения."""

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentic_design_group.agents.llm import LLMClient
from agentic_design_group.core.config import AppConfig, get_config
from agentic_design_group.core.state import ProjectState
from agentic_design_group.graph.nodes import make_nodes
from agentic_design_group.graph.routing import (
    ROLES,
    analysis_node_name,
    critique_node_name,
    route_after_analysis,
    route_after_synthesis,
    route_at_round_start,
)


def build_graph(
    client: LLMClient, config: AppConfig | None = None
) -> CompiledStateGraph[ProjectState, Any, Any, Any]:
    """Собирает граф «один запуск = один раунд» без чекпоинтера и прерываний.

    START -> start_round -> analyze_* (параллельно) | timeout (бюджет исчерпан)
    -> analysis_done
    -> critique_* (параллельно, если включены дебаты) -> synthesize
    -> doc_gen | timeout -> doc_gen | END.
    """
    cfg = config or get_config()
    nodes = make_nodes(client, cfg)

    analysis_names = [analysis_node_name(r) for r in ROLES]
    critique_names = [critique_node_name(r) for r in ROLES]

    builder = StateGraph(ProjectState)
    builder.add_node("start_round", nodes.start_round)
    builder.add_node("analysis_done", nodes.analysis_done)
    builder.add_node("synthesize", nodes.synthesize)
    builder.add_node("timeout", nodes.timeout)
    builder.add_node("doc_gen", nodes.doc_gen)
    for role in ROLES:
        builder.add_node(
            analysis_node_name(role), nodes.make_agent_node(role, "analysis")
        )
        builder.add_node(
            critique_node_name(role), nodes.make_agent_node(role, "critique")
        )

    builder.add_edge(START, "start_round")

    def at_round_start(state: ProjectState) -> list[str]:
        route = route_at_round_start(state, cfg)
        return [route] if isinstance(route, str) else route

    # Бюджет исчерпан -> timeout (анализ пропускается); иначе 4 агента анализа
    builder.add_conditional_edges(
        "start_round",
        at_round_start,
        {name: name for name in [*analysis_names, "timeout"]},
    )
    # Список в add_edge - соединение: analysis_done ждёт всех четырёх агентов
    builder.add_edge(analysis_names, "analysis_done")

    def after_analysis(state: ProjectState) -> list[str]:
        route = route_after_analysis(state, cfg)
        return [route] if isinstance(route, str) else route

    builder.add_conditional_edges(
        "analysis_done",
        after_analysis,
        {name: name for name in [*critique_names, "synthesize"]},
    )
    builder.add_edge(critique_names, "synthesize")

    def after_synthesis(state: ProjectState) -> str:
        return route_after_synthesis(state, cfg)

    builder.add_conditional_edges(
        "synthesize",
        after_synthesis,
        {"doc_gen": "doc_gen", "timeout": "timeout", "await_user": END},
    )
    builder.add_edge("timeout", "doc_gen")
    builder.add_edge("doc_gen", END)
    return builder.compile()
