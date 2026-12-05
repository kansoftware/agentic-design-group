import pytest

from agentic_design_group.graph.builder import build_graph


def test_graph_compilation():
    try:
        graph = build_graph()
        assert graph is not None
        # Проверяем наличие ключевых узлов
        nodes = graph.nodes
        assert "pm_node" in nodes
        assert "synthesize_node" in nodes
        assert "wait_user_node" in nodes
    except Exception as e:
        pytest.fail(f"Graph compilation failed: {e}")
